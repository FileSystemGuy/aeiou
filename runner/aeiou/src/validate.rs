//! The semantic rules of `schema/README.md` §4 (V1–V15), ported from `schema/check.py`. The
//! runner must reject everything the reference checker rejects; the structural rules the
//! JSON Schema states and serde cannot (identifier syntax, errno syntax, ranges, uniqueness)
//! are checked here too. Messages carry the `/`-joined path of the offending node, as
//! `check.py` prints it.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ast::*;

pub const RESERVED_PREFIX: &str = ".aeiou";

/// The protocols an abstract has names on: `s3` when a dataset or namespace declares it,
/// `posix` when one declares it (or none), when a `trace` node runs (its files are under
/// `--root`), or when no name is `s3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Protocols {
    pub posix: bool,
    pub s3: bool,
}

pub fn protocols(ast: &Ast, traces: bool) -> Protocols {
    let declared = ast
        .datasets
        .values()
        .map(|d| d.protocol)
        .chain(ast.namespaces.values().map(|n| n.protocol))
        .map(|p| p.unwrap_or_default());
    let (mut posix, mut s3) = (traces, false);
    for p in declared {
        match p {
            Protocol::Posix => posix = true,
            Protocol::S3 => s3 = true,
        }
    }
    Protocols { posix: posix || !s3, s3 }
}

/// The names of the run's scale (contract 0.32, brief item 85), read by `{param: NAME}` whether
/// declared or not: `replicas` and `gpus` the runner's, `tp` and `pp` 1 when undeclared.
/// Since contract 0.41 also `hosts` (`--ranks`) and `host_ranks` (`ceil(replicas / hosts)`),
/// the runner's.
pub const RESERVED: [&str; 6] = ["replicas", "tp", "pp", "gpus", "hosts", "host_ranks"];

/// The hooks a `hook` names (contract 0.41, rule V47), each one's generic meaning the runner's.
pub const HOOKS: [&str; 2] = ["drop_caches", "sync"];

/// What a contract version past the floor added (brief item 80): the version, the thing in a
/// document that needs it, and the test of a document that uses it. An addition to the
/// contract is a row here and in `schema/check.py`'s `SINCE`.
pub struct Since {
    pub version: &'static str,
    pub what: &'static str,
    pub used: fn(&Ast) -> bool,
}

/// Emptied when the floor rose to 0.29 (2026-11-23, brief item 82 stage 2): every row until
/// then, 0.24 to 0.28, is below it.
/// Emptied when the floor rose to 0.32 (2026-12-01, brief item 85: the run's scale reserved,
/// not an addition); its rows 0.30 and 0.31 below it.
/// Emptied when the floor rose to 0.36 (2026-12-03, brief item 83 (i)'s stage 2: `span`
/// retired for a measured `group`, not an addition); its rows 0.34 and 0.35 below it.
pub const SINCE: &[Since] = &[
    Since { version: "0.37", what: "a `compute`'s `recompute`", used: |ast| ast.any_node(&|n| matches!(n, Node::Compute { recompute: Some(_), .. })) },
    Since { version: "0.37", what: "a `demand_now`", used: |ast| ast.demand_now.load(std::sync::atomic::Ordering::Relaxed) },
    Since { version: "0.37", what: "a timeline's `window`", used: |ast| ast.has_window() },
    Since { version: "0.37", what: "a store of `present: touch` in a measured group", used: |ast| ast.touch_in_measured() },
    Since { version: "0.38", what: "a `state` namespace", used: |ast| ast.namespaces.values().any(|n| n.state == Some(true)) },
    Since { version: "0.39", what: "a measured group's `key` or `close`", used: |ast| !ast.groups.unmeasured_key.is_empty() || ast.any_node(&|n| matches!(n, Node::Span { key: Some(_), .. } | Node::Span { close: Some(_), .. })) },
    Since { version: "0.39", what: "a `count`", used: |ast| ast.any_node(&|n| matches!(n, Node::Count { .. })) },
    Since { version: "0.40", what: "a document's `sites`", used: |ast| ast.sites.is_some() },
    Since { version: "0.41", what: "a `hook`", used: |ast| ast.any_node(&|n| matches!(n, Node::Hook { .. })) },
    Since { version: "0.41", what: "an `emit`", used: |ast| ast.any_node(&|n| matches!(n, Node::Emit { .. })) },
    Since { version: "0.41", what: "a `clock`", used: |ast| ast.uses_041.clock },
    Since { version: "0.41", what: "a `word`", used: |ast| ast.uses_041.word },
    Since { version: "0.41", what: "a namespace's `content`", used: |ast| ast.namespaces.values().any(|n| n.content.is_some()) },
    Since { version: "0.41", what: "`hosts` or `host_ranks`", used: |ast| ast.uses_041.hosts },
    Since { version: "0.42", what: "an `access`", used: |ast| ast.any_node(&|n| matches!(n, Node::Access { .. })) },
    Since { version: "0.42", what: "a `permute`", used: |ast| ast.uses_042.permute },
    Since { version: "0.42", what: "a content's `field`", used: |ast| ast.namespaces.values().any(|n| n.content.as_ref().is_some_and(|c| reads_field(&c.word))) },
    Since { version: "0.43", what: "a `name_matches`", used: |ast| ast.uses_043.name_matches },
    Since { version: "0.43", what: "a `table`", used: |ast| ast.uses_043.table },
];

/// The lowest contract version that holds what the document uses, and the thing in it that
/// needs that version (`None` at the floor).
pub fn lowest(ast: &Ast, since: &[Since]) -> (&'static str, Option<&'static str>) {
    let mut need = (AST_FLOOR, None);
    for s in since {
        if version_key(s.version) > version_key(need.0) && (s.used)(ast) {
            need = (s.version, Some(s.what));
        }
    }
    need
}

/// Why the document's version is not the one it carries by that rule, in `check.py`'s words.
pub fn version_error(ast: &Ast, since: &[Since]) -> Option<String> {
    let (need, why) = lowest(ast, since);
    let v = ast.ast.as_str();
    if v == need {
        return None;
    }
    Some(if version_key(v) < version_key(need) {
        format!("version `{v}`, but the document holds {}, which contract `{need}` added: it carries `{need}`", why.unwrap_or("something"))
    } else {
        format!("version `{v}`, but the document holds nothing past contract `{need}`: an abstract carries the lowest version that holds what it uses, `{need}`")
    })
}

pub fn check(ast: &Ast) -> Vec<String> {
    let mut c = Checker { ast, given: None, errors: Vec::new(), ops: BTreeMap::new(), traces: false, consumes: BTreeMap::new(), drawing: RefCell::new(Vec::new()), elem_kinds: Default::default(), direct: Vec::new() };
    c.run();
    c.errors
}

/// Validate and return the op-kind counts (as `check.py` prints them) and where the opens with
/// `DIRECT` are, when there are no errors.
pub fn check_with_ops(ast: &Ast) -> Result<(BTreeMap<&'static str, usize>, Vec<String>), Vec<String>> {
    let mut c = Checker { ast, given: None, errors: Vec::new(), ops: BTreeMap::new(), traces: false, consumes: BTreeMap::new(), drawing: RefCell::new(Vec::new()), elem_kinds: Default::default(), direct: Vec::new() };
    c.run();
    if c.errors.is_empty() {
        Ok((c.ops, c.direct))
    } else {
        Err(c.errors)
    }
}

/// The rules again with the parameters in effect in place of the defaults (§3.57): rule V3
/// judges a `param` by its distribution's minimum, and a `--params-file` file or `--param` may
/// replace that distribution with one whose minimum is lower. Without this an `at` offset
/// of zero is a loop in the VM. Called from `Params::new`, so every subcommand gets it.
pub fn check_given(ast: &Ast, given: &BTreeMap<String, PValue>) -> Vec<String> {
    let mut c = Checker { ast, given: Some(given), errors: Vec::new(), ops: BTreeMap::new(), traces: false, consumes: BTreeMap::new(), drawing: RefCell::new(Vec::new()), elem_kinds: Default::default(), direct: Vec::new() };
    c.run();
    c.errors
}

/// The lesser of two V25 values, NaN when either is (an undefined value, refused as no finite
/// size): `f64::min` drops a NaN and Python's `min` answers by argument order, and the two
/// checkers must judge one document alike.
fn least_of(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() { f64::NAN } else { x.min(y) }
}

/// The greater of two V25 values, NaN when either is (`least_of`).
fn most_of(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() { f64::NAN } else { x.max(y) }
}

/// The least a dataset's size can be (rule V25): a number, or no bound at all.
#[derive(Clone, Copy)]
enum Least {
    Known(f64),
    Unbounded,
}

/// A number the document shows: a literal, or a parameter's value in effect.
#[derive(Clone, Copy)]
enum Number {
    Int(i64),
    Float(f64),
}

impl Number {
    fn value(self) -> f64 {
        match self {
            Number::Int(n) => n as f64,
            Number::Float(x) => x,
        }
    }

    /// As check.py prints it (`1e+20`, `1e-05`).
    fn text(self) -> String {
        match self {
            Number::Int(n) => n.to_string(),
            Number::Float(x) => crate::canon::python_float_repr(x),
        }
    }
}

/// V27: what each kind of value is called in a message.
fn kind_name(kind: &str) -> &'static str {
    match kind {
        "int" => "an integer",
        "float" => "a float",
        "bool" => "a bool",
        "str" => "a string",
        "none" => "null",
        "dist" => "a distribution",
        "array" => "an array",
        "seq" => "a seq",
        _ => "a handle",
    }
}

fn literal_kind(l: &Literal) -> &'static str {
    match l {
        Literal::Null => "none",
        Literal::Bool(_) => "bool",
        Literal::Int(_) => "int",
        Literal::Float(_) => "float",
        Literal::Str(_) => "str",
    }
}

fn pvalue_kind(v: &PValue) -> &'static str {
    match v {
        PValue::Scalar(l) => literal_kind(l),
        PValue::Dist(_) => "dist",
        PValue::Array(_) => "array",
    }
}

/// V27: where the runner needs an integer or a number it reads a float, rounded, and a bool as
/// 0 or 1.
const NOT_NUMBER: &[&str] = &["str", "none", "dist", "array", "handle", "seq"];
/// An operand of arithmetic is an integer or a float.
const NOT_OPERAND: &[&str] = &["str", "none", "dist", "array", "handle", "bool", "seq"];
/// A condition is a bool or an integer.
const NOT_CONDITION: &[&str] = &["str", "none", "dist", "array", "handle", "float", "seq"];
/// A phase's name is an integer or a string.
const NOT_NAME: &[&str] = &["float", "bool", "none", "dist", "array", "handle", "seq"];
/// A `str` field of a namespace object takes a string.
const NOT_STRING: &[&str] = &["int", "float", "bool", "none", "dist", "array", "handle", "seq"];

struct Checker<'a> {
    ast: &'a Ast,
    /// the parameter values in effect, when the check is on a run and not on the document
    given: Option<&'a BTreeMap<String, PValue>>,
    errors: Vec<String>,
    ops: BTreeMap<&'static str, usize>,
    /// Where the opens with `DIRECT` are (`actors/0/body/2`), for a run under `--posix mmap`
    /// to refuse (`FS_API_SWEEP.md` S-24).
    direct: Vec<String>,
    /// A `trace` node was seen: its files are under `--root`, POSIX names (V19).
    traces: bool,
    /// The `consume`s inside a loop, by dataset, in actor-name then document order, each with
    /// the innermost enclosing loop whose count varies with an enclosing one, if any (V6).
    consumes: BTreeMap<&'a str, Vec<(P, Option<P>)>>,
    /// V27: the parameters whose distributions `draw_kind` is following.
    drawing: RefCell<Vec<String>>,
    /// V27: the one kind of a parameter array's elements, once read (`None`: several).
    elem_kinds: RefCell<HashMap<String, Option<&'static str>>>,
}

#[derive(Clone)]
struct Scope<'a> {
    bindings: Vec<HashMap<&'a str, &'a ExprLike>>, // innermost last
    indices: Vec<&'a str>,
    /// indices provably ≥ 0 (rule V3): a `loop` whose `from` is absent or provably ≥ 0, every `parallel` and `loader`
    nonneg_indices: HashSet<&'a str>,
    fields: HashSet<&'a str>,
    forward: HashSet<&'a str>,
    /// The `let` names this body binds more than once: an `at` naming one is refused (V3).
    twice: HashSet<&'a str>,
    /// per level of `bindings`, the bindings there whose value varies (V6)
    varying: Vec<HashSet<&'a str>>,
    /// per level of `bindings`, the kind each binding there is known to have (V27)
    kinds: Vec<HashMap<&'a str, Option<&'static str>>>,
    /// per level of `bindings`, a dataset and an `input` namespace each binding there may name
    /// (V12, V14), found where it is bound: through an alias, either arm of a `cond`, an `at`
    reads: Vec<HashMap<&'a str, ReadOnly<'a>>>,
    /// the innermost enclosing frame whose count varies with an enclosing one (V6)
    count_varies: Option<P>,
    /// per level of `bindings`, whether it is the body of a `loop` (V31: a `prev` reads a
    /// `let` of one)
    loop_body: Vec<bool>,
    /// per level of `bindings`, whether a sub-actor walks it and those inside it: the index of
    /// a `parallel` or `loader`, and what a `timeline` holds (V31: it has not walked its
    /// parent's loop)
    forks: Vec<bool>,
    /// the `array`s in scope (V32), and a `store`'s `taken` (contract 0.19)
    arrays: HashSet<&'a str>,
    /// the arrays a `store`'s `taken` binds, which vary with what the tier holds (V6)
    taken: HashSet<&'a str>,
    /// the arrays a `holds` or a `set` bound (contract 0.28): ascending and distinct, what
    /// `set`, `run`, and `below` take
    sets: HashSet<&'a str>,
    /// the arrays of any kind bound in the body of the innermost loop or fork, or in one inside
    /// it that its loop holds: what `elem` and `len` read of one follows that loop's index, so
    /// `@` cannot recompute it (V33)
    here: HashSet<&'a str>,
    /// the bindings whose definition reads `published`, `entry` (V30), or `prev` (V31), by the
    /// rule: `@` cannot recompute them
    unpositional: HashMap<&'a str, &'static str>,
}

/// What `at_least` has judged: an expression by its place, and the bound.
type Seen = HashMap<(*const Expr, i64), bool>;

/// A dataset and an `input` namespace a binding may name, the first found of each (V12, V14).
type ReadOnly<'a> = (Option<&'a str>, Option<&'a str>);

/// State shared across every scope of one actor, as `check.py` shares `channels` and `written`.
#[derive(Default)]
struct ActorState<'a> {
    channels: HashSet<&'a str>,
    written: HashSet<&'a str>,
    /// Inside a `parallel`, `loader`, or `timeline` body: the handles opened so far in the innermost one
    /// (by their `Debug` form, as `check.py` compares them by their JSON), for V24.
    fork_opens: Option<Vec<String>>,
    /// V26: inside a `loader` body, the loader's name and the path of the body it is in.
    loader: Option<(&'a str, P)>,
    /// V26: the actor's channel declarations (`channel` and `loader`), by name: the path of the
    /// body each is in, and whether a loop encloses it.
    sites: HashMap<&'a str, Vec<(P, bool)>>,
    /// V30: the enclosing timeline's name and the keys its `publish`es give.
    timeline: Option<(&'a str, BTreeSet<&'a str>)>,
    /// V30: the actor being checked has a timeline.
    planned: bool,
    /// V39: the enclosing timeline's order follows the run (contract 0.30, `order: "run"`).
    run_order: bool,
    /// V37: the names of the enclosing timeline's body that hold what a cache held when a lane
    /// asked, or a value computed from one.
    fed: BTreeSet<&'a str>,
    /// V32: the loops enclosing the node being checked.
    loops: usize,
    /// V33: the enclosing timeline's caches, each with its unit and what it does when full.
    caches: HashMap<&'a str, (CacheUnit, Full)>,
    /// V31: the next `body` is a `loop`'s.
    loop_next: bool,
    /// V33: checking a cache's `order`, where `cached` may be read.
    in_order: bool,
    /// V33: checking a cache's `evict` `when` and `count`, where `used` and `entries` read that
    /// cache at the tick (contract 0.29).
    in_evict: Option<&'a str>,
    /// V35: checking an `on_evict` body, where `victim` may be read.
    in_on_evict: bool,
    /// V35, V36 (contract 0.22): checking a body that only issues ops, an `on_evict`'s or a
    /// `submit`'s, with its rule: it reads no state of its timeline (`published`, `entry`).
    op_body: Option<(&'static str, &'static str)>,
    /// V34: the enclosing timeline's resources, and the holds its `acquire`s and `store`s name.
    resources: HashSet<&'a str>,
    holds: BTreeSet<&'a str>,
    /// V36: the enclosing timeline's workers, and the span being checked.
    workers: HashSet<&'a str>,
    span: Option<&'a str>,
    /// V30: a walk of the actor so far has passed a timeline.
    walked: bool,
    /// V37, V41: what an enclosing condition, bound, or width reads that follows the run.
    fed_by: Option<String>,
}

impl ActorState<'_> {
    /// V37, V41: enter a statement whose condition, bounds, or width `exprs` are: when one follows
    /// the run, so does how often what is in it is walked (`fed_by`). What to put back after it. As
    /// check.py's `under_fed`.
    fn under_fed<'e>(&mut self, exprs: impl IntoIterator<Item = &'e Expr>) -> Option<String> {
        let outer = self.fed_by.clone();
        if self.run_order && outer.is_none() {
            self.fed_by = exprs.into_iter().find_map(|e| fed_read(e, &self.fed));
        }
        outer
    }
}

impl<'a> Scope<'a> {
    fn new(fields: HashSet<&'a str>) -> Self {
        Scope { bindings: vec![HashMap::new()], indices: Vec::new(), nonneg_indices: HashSet::new(), fields, forward: HashSet::new(), twice: HashSet::new(), varying: vec![HashSet::new()], kinds: vec![HashMap::new()], reads: vec![HashMap::new()], count_varies: None, loop_body: vec![false], forks: vec![false], arrays: HashSet::new(), taken: HashSet::new(), sets: HashSet::new(), here: HashSet::new(), unpositional: HashMap::new() }
    }

    fn child(&self) -> Self {
        let mut s = self.clone();
        s.bindings.push(HashMap::new());
        s.varying.push(HashSet::new());
        s.kinds.push(HashMap::new());
        s.reads.push(HashMap::new());
        s.loop_body.push(false);
        s.forks.push(false);
        s.forward = HashSet::new();
        s.twice = HashSet::new();
        s
    }

    fn with_index(&self, name: &'a str, nonneg: bool, count_varies: Option<P>) -> Self {
        let mut s = self.child();
        s.indices.push(name);
        s.here = HashSet::new();
        if nonneg {
            s.nonneg_indices.insert(name);
        } else {
            s.nonneg_indices.remove(name);
        }
        if count_varies.is_some() {
            s.count_varies = count_varies;
        }
        s
    }

    /// This scope as a sub-actor's.
    fn forked(mut self) -> Self {
        *self.forks.last_mut().unwrap() = true;
        self
    }

    fn bind(&mut self, name: &'a str, value: &'a ExprLike, varies: bool, kind: Option<&'static str>, reads: ReadOnly<'a>) {
        self.bindings.last_mut().unwrap().insert(name, value);
        self.kinds.last_mut().unwrap().insert(name, kind);
        self.reads.last_mut().unwrap().insert(name, reads);
        let v = self.varying.last_mut().unwrap();
        if varies {
            v.insert(name);
        } else {
            v.remove(name);
        }
    }

    fn is_varying(&self, name: &str) -> bool {
        self.bindings.iter().zip(&self.varying).rev().find(|(b, _)| b.contains_key(name)).map_or(false, |(_, v)| v.contains(name))
    }

    fn kind_of(&self, name: &str) -> Option<&'static str> {
        self.bindings.iter().zip(&self.kinds).rev().find(|(b, _)| b.contains_key(name)).and_then(|(_, k)| k.get(name).copied().flatten())
    }

    /// The dataset and the `input` namespace the binding `name` may name (V12, V14).
    fn reads_of(&self, name: &str) -> ReadOnly<'a> {
        self.bindings.iter().zip(&self.reads).rev().find(|(b, _)| b.contains_key(name)).and_then(|(_, r)| r.get(name).copied()).unwrap_or_default()
    }

    fn lookup(&self, name: &str) -> Option<&'a ExprLike> {
        self.bindings.iter().rev().find_map(|m| m.get(name).copied())
    }
}

/// V1: the parameters a value names with `param`, anywhere in it (a distribution's arguments,
/// a mixture's arms, an expression's operands, a handle's expressions; not a namespace
/// object's field names, which are names, not nodes). As `check.py`'s `param_refs`.
fn pvalue_refs<'a>(v: &'a PValue, out: &mut BTreeSet<&'a str>) {
    match v {
        PValue::Dist(d) => dist_refs(d, out),
        PValue::Array(a) => a.iter().for_each(|x| pvalue_refs(x, out)),
        PValue::Scalar(_) => {}
    }
}

fn dist_refs<'a>(d: &'a Dist, out: &mut BTreeSet<&'a str>) {
    match d {
        Dist::Const(e) => expr_refs(e, out),
        Dist::Uniform { lo, hi } => {
            expr_refs(lo, out);
            expr_refs(hi, out);
        }
        Dist::Normal { mean, sd, min, max } => {
            expr_refs(mean, out);
            expr_refs(sd, out);
            min.iter().chain(max.iter()).for_each(|e| expr_refs(e, out));
        }
        Dist::Lognormal { median, min, max, .. } => {
            expr_refs(median, out);
            min.iter().chain(max.iter()).for_each(|e| expr_refs(e, out));
        }
        Dist::Mixture(arms) => arms.iter().filter_map(|a| a.dist.as_ref()).for_each(|d| distref_refs(d, out)),
        Dist::Uniform64 {} | Dist::Empirical { .. } | Dist::Zipf { .. } | Dist::Hotset { .. } => {}
    }
}

fn distref_refs<'a>(d: &'a DistRef, out: &mut BTreeSet<&'a str>) {
    match d {
        DistRef::Dist(d) => dist_refs(d, out),
        DistRef::Expr(e) => expr_refs(e, out),
    }
}

fn expr_refs<'a>(e: &'a Expr, out: &mut BTreeSet<&'a str>) {
    let Expr::Node(n) = e else {
        return;
    };
    match n.as_ref() {
        ExprNode::Param(name) => {
            out.insert(name.as_str());
        }
        ExprNode::Index(_) | ExprNode::Ref(_) | ExprNode::Actor(_) | ExprNode::Len(_) | ExprNode::Sum(_) | ExprNode::Count(_) | ExprNode::Dirs(_)
        | ExprNode::Now(_) | ExprNode::DemandNow(_) | ExprNode::Cached(_) | ExprNode::Used(_) | ExprNode::Entries(_) | ExprNode::Victim(_) | ExprNode::Member(_)
        | ExprNode::Clock(_) | ExprNode::Word(_) | ExprNode::Field(_) => {}
        ExprNode::Published(arg) => arg.group().into_iter().for_each(|g| expr_refs(g, out)),
        ExprNode::Entry { group, index, .. } => {
            group.iter().for_each(|g| expr_refs(g, out));
            expr_refs(index, out)
        }
        ExprNode::At { index, .. } | ExprNode::Elem { index, .. } | ExprNode::Run { from: index, .. } | ExprNode::Below { bound: index, .. } => expr_refs(index, out),
        ExprNode::Prev { init, .. } => expr_refs(init, out),
        ExprNode::Fresh(f) => expr_refs(&f.n, out),
        ExprNode::SeqLen(e) => expr_refs(e, out),
        ExprNode::Shared { id: a, n: b } | ExprNode::Prefix([a, b]) | ExprNode::Cat([a, b]) => {
            expr_refs(a, out);
            expr_refs(b, out);
        }
        ExprNode::ChunkKey { seq, chunk, per } => [seq, chunk, per].into_iter().for_each(|e| expr_refs(e, out)),
        ExprNode::Permute(pm) => [&pm.n, &pm.seed, &pm.at].into_iter().for_each(|e| expr_refs(e, out)),
        ExprNode::NameMatches(nm) => handle_refs(&nm.of, out),
        ExprNode::Table(t) => {
            t.exprs().into_iter().for_each(|e| expr_refs(e, out));
            if let Some((Bounds::Array(name), _)) = t.bounds() {
                out.insert(name.as_str());
            }
            for v in t.arms() {
                match v {
                    ExprLike::Expr(e) => expr_refs(e, out),
                    ExprLike::Dist(d) => dist_refs(d, out),
                    ExprLike::Handle(h) => handle_refs(h, out),
                }
            }
        }
        ExprNode::Draw(d) => distref_refs(&d.dist, out),
        ExprNode::Size(h) | ExprNode::Offset(h) | ExprNode::UnitIndex(h) | ExprNode::Units(h) | ExprNode::Chunks(h) => handle_refs(h, out),
        ExprNode::Add(a) | ExprNode::Sub(a) | ExprNode::Mul(a) | ExprNode::Div(a) | ExprNode::Mod(a) | ExprNode::CeilDiv(a) | ExprNode::Min(a)
        | ExprNode::Max(a) | ExprNode::Eq(a) | ExprNode::Ne(a) | ExprNode::Lt(a) | ExprNode::Le(a) | ExprNode::Gt(a) | ExprNode::Ge(a) => {
            a.iter().for_each(|e| expr_refs(e, out))
        }
        ExprNode::And(a) | ExprNode::Or(a) => a.iter().for_each(|e| expr_refs(e, out)),
        ExprNode::Neg(e) | ExprNode::Not(e) => expr_refs(e, out),
        ExprNode::Cond(c) => {
            expr_refs(&c.test, out);
            for v in [&c.then, &c.otherwise] {
                match v {
                    ExprLike::Expr(e) => expr_refs(e, out),
                    ExprLike::Dist(d) => dist_refs(d, out),
                    ExprLike::Handle(h) => handle_refs(h, out),
                }
            }
        }
    }
}

fn handle_refs<'a>(h: &'a Handle, out: &mut BTreeSet<&'a str>) {
    match h {
        Handle::Ref(_) | Handle::Consume(_) | Handle::Inventory(_) => {}
        Handle::File(f) => {
            f.id.iter().chain(f.chunk.iter()).for_each(|e| expr_refs(e, out));
            if let Some(of) = &f.of {
                handle_refs(of, out);
            }
        }
        Handle::Dir { id, .. } => expr_refs(id, out),
        Handle::Object { fields, .. } => fields.values().for_each(|e| expr_refs(e, out)),
        Handle::Pick(pick) => {
            if let Some(d) = &pick.dist {
                distref_refs(d, out);
            }
        }
        Handle::Unit(u) => {
            handle_refs(&u.of, out);
            if let Some(e) = &u.index {
                expr_refs(e, out);
            }
        }
        Handle::Column(c) => {
            handle_refs(&c.of, out);
            expr_refs(&c.index, out);
        }
    }
}

/// The arrays the statements of a body bind in it: a `holds`, a `set`, an `answered`, a store's
/// `taken`, and an `array`, those of a measured group, transparent to scope (V40), among them.
/// As check.py's `arrays_of`.
fn arrays_of<'a>(nodes: &'a [Node], out: &mut HashSet<&'a str>) {
    for n in nodes {
        match n {
            Node::Holds { bind: b, .. } | Node::Set { bind: b, .. } | Node::Answered { bind: b, .. } | Node::Store { taken: Some(b), .. } | Node::Array { name: b, .. } => {
                out.insert(b.as_str());
            }
            Node::Span { body, .. } => arrays_of(body, out),
            _ => {}
        }
    }
}

/// V30, V31: the rule a definition falls under when it reads the timeline (`published`,
/// `entry`) or a `prev` directly, or (V33) an array of `here`, bound in the definition's loop.
fn unpositional(v: &ExprLike, here: &HashSet<&str>) -> Option<&'static str> {
    fn walk(e: &Expr, here: &HashSet<&str>) -> Option<&'static str> {
        let Expr::Node(n) = e else { return None };
        match n.as_ref() {
            ExprNode::Published(_) | ExprNode::Entry { .. } | ExprNode::Now(_) => Some("V30"),
            ExprNode::Len(a) | ExprNode::Elem { array: a, .. } if here.contains(a.as_str()) => Some("V33a"),
            ExprNode::DemandNow(_) => Some("V41"),
            ExprNode::Prev { .. } => Some("V31"),
            // what a cache holds as the step being walked sees it (contract 0.29: these stand
            // where a `probe` and a `used` bound a name)
            ExprNode::Run { .. } | ExprNode::Below { .. } | ExprNode::Used(_) | ExprNode::Entries(_) => Some("V33r"),
            // every other kind by what it is made of: a draw's arguments, a handle's fields, a
            // `name_matches`'s path (RC2: `draw(uniform(0, now))` had passed)
            _ => {
                let mut rule = None;
                each_child(e, &mut |c| rule = rule.or_else(|| walk(c, here)));
                rule
            }
        }
    }
    let mut rule = None;
    each_in_exprlike(v, &mut |e| rule = rule.or_else(|| walk(e, here)));
    rule
}

/// V37: what in `e` follows the run, in the document's words: a cache's fill, the lane's
/// clock, or a name of `fed` (`fed_names`), wherever in it: a draw's arguments, a handle's
/// fields. `published`, `entry`, and `prev` are not looked into: a run's demand fingerprint is
/// compared with the dry run's.
fn fed_read(e: &Expr, fed: &BTreeSet<&str>) -> Option<String> {
    let Expr::Node(n) = e else { return None };
    let name = |s: &String| fed.contains(s.as_str()).then(|| format!("`{s}`"));
    match n.as_ref() {
        ExprNode::Published(_) | ExprNode::Entry { .. } | ExprNode::Prev { .. } => None,
        ExprNode::Used(_) => Some("`used`".into()),
        ExprNode::Entries(_) => Some("`entries`".into()),
        ExprNode::Now(_) => Some("`now`".into()),
        ExprNode::Ref(s) | ExprNode::Index(s) | ExprNode::Len(s) | ExprNode::Sum(s) => name(s),
        ExprNode::At { name: s, index } | ExprNode::Elem { array: s, index } | ExprNode::Run { array: s, from: index } | ExprNode::Below { array: s, bound: index } => name(s).or_else(|| fed_read(index, fed)),
        // these hold handles, whose names `each_child` does not give
        ExprNode::Size(h) | ExprNode::Offset(h) | ExprNode::UnitIndex(h) | ExprNode::Units(h) | ExprNode::Chunks(h) => fed_handle(h, fed),
        ExprNode::NameMatches(nm) => fed_handle(&nm.of, fed),
        ExprNode::Table(t) => t.exprs().into_iter().find_map(|x| fed_read(x, fed)).or_else(|| t.arms().find_map(|v| fed_like(v, fed))),
        ExprNode::Cond(c) => fed_read(&c.test, fed).or_else(|| [&c.then, &c.otherwise].into_iter().find_map(|v| fed_like(v, fed))),
        _ => {
            let mut found = None;
            each_child(e, &mut |c| found = found.take().or_else(|| fed_read(c, fed)));
            found
        }
    }
}

fn fed_like(v: &ExprLike, fed: &BTreeSet<&str>) -> Option<String> {
    if let ExprLike::Handle(h) = v {
        return fed_handle(h, fed);
    }
    let mut found = None;
    each_in_exprlike(v, &mut |c| found = found.take().or_else(|| fed_read(c, fed)));
    found
}

fn fed_handle(h: &Handle, fed: &BTreeSet<&str>) -> Option<String> {
    match h {
        Handle::Ref(s) => fed.contains(s.as_str()).then(|| format!("`{s}`")),
        Handle::File(f) => f.id.iter().chain(f.chunk.iter()).find_map(|e| fed_read(e, fed)).or_else(|| f.of.as_ref().and_then(|of| fed_handle(of, fed))),
        Handle::Unit(u) => fed_handle(&u.of, fed).or_else(|| u.index.as_ref().and_then(|e| fed_read(e, fed))),
        Handle::Column(c) => fed_handle(&c.of, fed).or_else(|| fed_read(&c.index, fed)),
        Handle::Dir { .. } | Handle::Object { .. } | Handle::Pick(_) | Handle::Consume(_) | Handle::Inventory(_) => {
            let mut found = None;
            each_in_handle(h, &mut |c| found = found.take().or_else(|| fed_read(c, fed)));
            found
        }
    }
}

/// V37: the names in a timeline's body that follow the run: what a `holds`, a `set`, and a
/// store's `found` and `taken` bind, and every `let` and `array` whose value (or count) reads
/// one of them, a cache's fill, or the lane's clock, and every loop's and `parallel`'s index
/// whose `from` or `step` does, to a fixed point. By name, whatever the scope.
fn fed_names(nodes: &[Node]) -> BTreeSet<&str> {
    /// What a name's value is made of: a `let`'s value, or expressions.
    enum Made<'a> {
        Like(&'a ExprLike),
        Of(Vec<&'a Expr>),
    }
    fn walk<'a>(nodes: &'a [Node], fed: &mut BTreeSet<&'a str>, lets: &mut Vec<(&'a str, Made<'a>)>) {
        for n in nodes {
            if let Node::Loop { index, from, step, .. } | Node::Parallel { index, from, step, .. } = n {
                lets.push((index.as_str(), Made::Of(from.iter().chain(step.iter()).collect())));
            }
            match n {
                Node::Holds { bind, .. } | Node::Set { bind, .. } => {
                    fed.insert(bind.as_str());
                }
                Node::Answered { bind, body, .. } => {
                    fed.insert(bind.as_str());
                    walk(body, fed, lets);
                }
                Node::Store { found, taken, .. } => fed.extend(found.iter().chain(taken.iter()).map(String::as_str)),
                Node::Let { name, value } => lets.push((name.as_str(), Made::Like(value))),
                Node::Array { name, count, value, .. } => lets.push((name.as_str(), Made::Of(vec![count, value]))),
                Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Phase { body, .. } | Node::Span { body, .. } | Node::Submit { body, .. } => walk(body, fed, lets),
                Node::Cond { then, otherwise, .. } => {
                    walk(then, fed, lets);
                    if let Some(b) = otherwise {
                        walk(b, fed, lets);
                    }
                }
                Node::Answer { then, otherwise, .. } => {
                    walk(then, fed, lets);
                    walk(otherwise, fed, lets);
                }
                _ => {}
            }
        }
    }
    let (mut fed, mut lets) = (BTreeSet::new(), Vec::new());
    walk(nodes, &mut fed, &mut lets);
    let reads = |m: &Made, fed: &BTreeSet<&str>| match m {
        Made::Like(v) => fed_like(v, fed).is_some(),
        Made::Of(es) => es.iter().any(|e| fed_read(e, fed).is_some()),
    };
    loop {
        let more: Vec<&str> = lets.iter().filter(|(n, m)| !fed.contains(n) && reads(m, &fed)).map(|(n, _)| *n).collect();
        if more.is_empty() {
            return fed;
        }
        fed.extend(more);
    }
}

/// V39: the errors the ops of a body expect, through its loops and conditions: an op with
/// `expect` is an answering op (contract 0.34). As check.py's `expects`.
pub fn expects(nodes: &[Node]) -> BTreeSet<&str> {
    let mut out = BTreeSet::new();
    for n in nodes {
        if let Some(e) = n.expect() {
            out.extend(e.iter().map(String::as_str));
        }
        match n {
            // a `parallel`, a measured group, or another kind an answering body may not hold is
            // refused for itself, never as a body with no answering op (RC3)
            Node::Loop { body, .. } | Node::Phase { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Submit { body, .. }
            | Node::Answered { body, .. } | Node::Span { body, .. } | Node::Timeline { body, .. } => out.extend(expects(body)),
            Node::Cond { then, otherwise, .. } => {
                out.extend(expects(then));
                if let Some(b) = otherwise {
                    out.extend(expects(b));
                }
            }
            Node::Answer { op, then, otherwise, .. } => {
                out.extend(op.expect().unwrap_or_default().iter().map(String::as_str));
                out.extend(expects(then));
                out.extend(expects(otherwise));
            }
            _ => {}
        }
    }
    out
}

/// V39: the `answered`s nested in a statement of a span's body (at index `at`), with their paths.
fn nested_answered(nodes: &[Node], pp: &P, at: usize, out: &mut Vec<P>) {
    for (k, n) in nodes.iter().enumerate() {
        let np = p(pp, &[&(at + k).to_string(), n.kind()]);
        match n {
            Node::Loop { body, .. } | Node::Phase { body, .. } => inner(body, &p(&np, &["body"]), out),
            Node::Cond { then, otherwise, .. } => {
                inner(then, &p(&np, &["then"]), out);
                if let Some(b) = otherwise {
                    inner(b, &p(&np, &["else"]), out);
                }
            }
            _ => {}
        }
    }
    fn inner(nodes: &[Node], pp: &P, out: &mut Vec<P>) {
        for (i, n) in nodes.iter().enumerate() {
            if matches!(n, Node::Answered { .. }) {
                out.push(p(pp, &[&i.to_string(), "answered"]));
            }
        }
        nested_answered(nodes, pp, 0, out);
    }
}

/// V35: the statements an `on_evict` body may not hold, with their paths: anything that plans
/// time, holds, or changes a cache or a timeline (a body issues its victim's ops at its tick).
fn evict_bans(nodes: &[Node], pp: &P, out: &mut Vec<(P, &'static str)>) {
    for (i, n) in nodes.iter().enumerate() {
        let np = p(pp, &[&i.to_string()]);
        match n {
            Node::Compute { .. } | Node::Holds { .. } | Node::Touch { .. } | Node::Store { .. } | Node::Acquire { .. }
            | Node::Release { .. } | Node::Publish { .. } | Node::Demand { .. } | Node::Count { .. } | Node::Parallel { .. } | Node::Loader { .. } | Node::Channel { .. } | Node::Put { .. }
            | Node::Take { .. } | Node::Barrier { .. } | Node::Timeline { .. } | Node::Trace { .. } | Node::Submit { .. } | Node::Answered { .. } | Node::Span { .. } => out.push((np, n.kind())),
            Node::Loop { body, .. } | Node::Phase { body, .. } => evict_bans(body, &p(&np, &[n.kind(), "body"]), out),
            Node::Cond { then, otherwise, .. } => {
                evict_bans(then, &p(&np, &["cond", "then"]), out);
                if let Some(b) = otherwise {
                    evict_bans(b, &p(&np, &["cond", "else"]), out);
                }
            }
            Node::Answer { then, otherwise, .. } => {
                evict_bans(then, &p(&np, &["answer", "then"]), out);
                evict_bans(otherwise, &p(&np, &["answer", "else"]), out);
            }
            _ => {}
        }
    }
}

/// V36: the statements a `span` may not hold, with their paths: those that move the lane's
/// planned clock or wait in planned time, which D, a storage wait, must not include. A
/// `submit`'s body is a worker's, not the span's.
fn span_bans(nodes: &[Node], pp: &P, out: &mut Vec<(P, &'static str)>) {
    for (i, n) in nodes.iter().enumerate() {
        let np = p(pp, &[&i.to_string()]);
        match n {
            // contract 0.36: a measured group may hold a `compute` and an `acquire` (a request's
            // time to first token holds its slot's wait and its prefill); contract 0.37: and a
            // store of `present: touch`, which may wait for its cache's room (G1's admission)
            Node::Parallel { .. } => out.push((np, n.kind())),
            Node::Loop { body, .. } | Node::Phase { body, .. } => span_bans(body, &p(&np, &[n.kind(), "body"]), out),
            Node::Cond { then, otherwise, .. } => {
                span_bans(then, &p(&np, &["cond", "then"]), out);
                if let Some(b) = otherwise {
                    span_bans(b, &p(&np, &["cond", "else"]), out);
                }
            }
            Node::Answer { then, otherwise, .. } => {
                span_bans(then, &p(&np, &["answer", "then"]), out);
                span_bans(otherwise, &p(&np, &["answer", "else"]), out);
            }
            _ => {}
        }
    }
}

/// V36 (contract 0.24): the statements a `span` outside a timeline may not hold, with their
/// paths: emulated compute, a wait on another actor, a scope of its own. Its own ops and a
/// joined `parallel`'s are what it measures.
fn span_bans_outside(nodes: &[Node], pp: &P, out: &mut Vec<(P, &'static str)>) {
    for (i, n) in nodes.iter().enumerate() {
        let np = p(pp, &[&i.to_string()]);
        match n {
            Node::Compute { .. } | Node::Barrier { .. } | Node::Channel { .. } | Node::Put { .. } | Node::Take { .. } | Node::Loader { .. }
            | Node::Timeline { .. } | Node::Trace { .. } => out.push((np, n.kind())),
            Node::Loop { body, .. } | Node::Phase { body, .. } | Node::Parallel { body, .. } => span_bans_outside(body, &p(&np, &[n.kind(), "body"]), out),
            Node::Cond { then, otherwise, .. } => {
                span_bans_outside(then, &p(&np, &["cond", "then"]), out);
                if let Some(b) = otherwise {
                    span_bans_outside(b, &p(&np, &["cond", "else"]), out);
                }
            }
            _ => {}
        }
    }
}

/// V34: the holds the `acquire`s and `store`s of a timeline's body name, anywhere in it.
fn holds<'a>(nodes: &'a [Node], out: &mut BTreeSet<&'a str>) {
    for n in nodes {
        match n {
            Node::Acquire { hold, .. } | Node::Store { hold: Some(hold), .. } => {
                out.insert(hold.as_str());
            }
            Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Span { body, .. } => holds(body, out),
            Node::Cond { then, otherwise, .. } => {
                holds(then, out);
                if let Some(b) = otherwise {
                    holds(b, out);
                }
            }
            _ => {}
        }
    }
}

/// V33: the first thing a cache's `order` reads that it may not (an order reads parameters,
/// literals, and `cached`, through arithmetic, comparisons, and `cond`), by its JSON key.
fn order_reads(e: &Expr) -> Option<&'static str> {
    plan_reads(e, Some("cached"))
}

/// V33 (contract 0.19): what a cache's `evict` reads that it may not: its `when` and `count`
/// read parameters, literals, and the cache's `used` and `entries` (`also` "used"), its `every`
/// and an `on_evict`'s `lanes` only parameters and literals (`also` `None`).
fn plan_reads(e: &Expr, also: Option<&'static str>) -> Option<&'static str> {
    let Expr::Node(n) = e else { return None };
    let like = |l: &ExprLike| match l {
        ExprLike::Expr(e) => plan_reads(e, also),
        _ => Some("a handle"),
    };
    let r = |e: &Expr| plan_reads(e, also);
    match n.as_ref() {
        ExprNode::Param(_) => None,
        ExprNode::Cached(_) => if also == Some("cached") { None } else { Some("cached") },
        ExprNode::Used(_) => if also == Some("used") { None } else { Some("used") },
        ExprNode::Entries(_) => if also == Some("used") { None } else { Some("entries") },
        ExprNode::Victim(_) => Some("victim"),
        ExprNode::Member(_) => Some("member"),
        ExprNode::Add(a) | ExprNode::Sub(a) | ExprNode::Mul(a) | ExprNode::Div(a) | ExprNode::Mod(a) | ExprNode::CeilDiv(a) | ExprNode::Min(a)
        | ExprNode::Max(a) | ExprNode::Eq(a) | ExprNode::Ne(a) | ExprNode::Lt(a) | ExprNode::Le(a) | ExprNode::Gt(a) | ExprNode::Ge(a) => a.iter().find_map(r),
        ExprNode::And(a) | ExprNode::Or(a) => a.iter().find_map(r),
        ExprNode::Neg(e) | ExprNode::Not(e) => r(e),
        ExprNode::Cond(c) => r(&c.test).or_else(|| like(&c.then)).or_else(|| like(&c.otherwise)),
        ExprNode::Table(t) => t.exprs().into_iter().find_map(r).or_else(|| t.arms().find_map(like)),
        ExprNode::NameMatches(_) => Some("name_matches"),
        ExprNode::Index(_) => Some("index"),
        ExprNode::Ref(_) => Some("ref"),
        ExprNode::At { .. } => Some("at"),
        ExprNode::Actor(_) => Some("actor"),
        ExprNode::Draw(_) => Some("draw"),
        ExprNode::Elem { .. } => Some("elem"),
        ExprNode::Len(_) => Some("len"),
        ExprNode::Run { .. } => Some("run"),
        ExprNode::Below { .. } => Some("below"),
        ExprNode::Sum(_) => Some("sum"),
        ExprNode::Size(_) => Some("size"),
        ExprNode::Offset(_) => Some("offset"),
        ExprNode::UnitIndex(_) => Some("unit_index"),
        ExprNode::Units(_) => Some("units"),
        ExprNode::Chunks(_) => Some("chunks"),
        ExprNode::Count(_) => Some("count"),
        ExprNode::Dirs(_) => Some("dirs"),
        ExprNode::Published(_) => Some("published"),
        ExprNode::Entry { .. } => Some("entry"),
        ExprNode::Prev { .. } => Some("prev"),
        ExprNode::Fresh(_) => Some("fresh"),
        ExprNode::Shared { .. } => Some("shared"),
        ExprNode::Prefix(_) => Some("prefix"),
        ExprNode::Cat(_) => Some("cat"),
        ExprNode::SeqLen(_) => Some("seq_len"),
        ExprNode::ChunkKey { .. } => Some("chunk_key"),
        ExprNode::Permute(_) => Some("permute"),
        ExprNode::Now(_) => Some("now"),
        ExprNode::DemandNow(_) => Some("demand_now"),
        ExprNode::Clock(_) => Some("clock"),
        ExprNode::Word(_) => Some("word"),
        ExprNode::Field(_) => Some("field"),
    }
}

/// V48: whether a content's `word` reads `word`, the instance, parameters, and literals alone,
/// combined by `add`, `sub`, `mul`, `div`, `mod`, `ceil_div`, `min`, `max`, and `neg`. As
/// `schema/check.py`'s `content_word`.
fn content_word(e: &Expr, ast: &Ast, fields: &BTreeMap<String, FieldType>) -> bool {
    let n = match e {
        Expr::Lit(Literal::Int(_)) => return true,
        Expr::Lit(_) => return false,
        Expr::Node(n) => n,
    };
    match n.as_ref() {
        ExprNode::Word(_) => true,
        // contract 0.42: an integer field of the written object
        ExprNode::Field(name) => fields.get(name) == Some(&FieldType::Int),
        ExprNode::Actor(_) => true,
        ExprNode::Param(name) => ast.params.contains_key(name) || RESERVED.contains(&name.as_str()),
        ExprNode::Neg(x) => content_word(x, ast, fields),
        ExprNode::Add(x) | ExprNode::Sub(x) | ExprNode::Mul(x) | ExprNode::Div(x) | ExprNode::Mod(x) | ExprNode::CeilDiv(x) | ExprNode::Min(x) | ExprNode::Max(x) => {
            x.iter().all(|x| content_word(x, ast, fields))
        }
        _ => false,
    }
}

/// V30: the keys the `publish`es of timeline `name` give, anywhere in its body.
fn publishes<'a>(nodes: &'a [Node], name: &str, out: &mut BTreeSet<&'a str>) {
    for n in nodes {
        match n {
            Node::Publish { timeline, values, .. } if timeline == name => out.extend(values.keys().map(String::as_str)),
            Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Timeline { body, .. } | Node::Span { body, .. } => publishes(body, name, out),
            Node::Cond { then, otherwise, .. } => {
                publishes(then, name, out);
                if let Some(b) = otherwise {
                    publishes(b, name, out);
                }
            }
            _ => {}
        }
    }
}

fn is_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.chars().next().map_or(false, |c| c.is_ascii_lowercase() || c == '_')
        && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn is_errno(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b.len() <= 16 && b[0] == b'E' && b[1..].iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
}

pub fn dataset_root(d: &Dataset) -> String {
    let prefix = d.pattern.split('{').next().unwrap_or("");
    prefix.rsplit_once('/').map(|(a, _)| a).unwrap_or("").to_string()
}

/// The pattern's component directly below the dataset's root: the names it can put there.
fn inventory_sibling(d: &Dataset) -> String {
    let root = dataset_root(d);
    let rest = if root.is_empty() { d.pattern.as_str() } else { d.pattern.get(root.len() + 1..).unwrap_or("") };
    rest.split('/').next().unwrap_or("").to_string()
}

/// Whether `name` matches a component of a pattern that parses, each `{field}` standing for one
/// or more of the characters an integer field can format to (digits, hex digits, a sign, padding).
fn glob_component(component: &str, name: &str) -> bool {
    let mut parts: Vec<&str> = Vec::new();
    let mut rest = component;
    while let Some(open) = rest.find('{') {
        parts.push(&rest[..open]);
        let close = rest[open..].find('}').expect("a pattern that parses closes every field");
        rest = &rest[open + close + 1..];
    }
    parts.push(rest);
    fn m(parts: &[&str], s: &str) -> bool {
        let (first, more) = (parts[0], &parts[1..]);
        let Some(s) = s.strip_prefix(first) else { return false };
        if more.is_empty() {
            return s.is_empty();
        }
        let run = s.bytes().take_while(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c) || *c == b'-' || *c == b' ').count();
        (1..=run).any(|i| m(more, &s[i..]))
    }
    m(&parts, name)
}

pub fn namespace_root(pattern: &str) -> String {
    let prefix = pattern.split('{').next().unwrap_or("");
    prefix.rsplit_once('/').map(|(a, _)| a).unwrap_or("").to_string()
}

type P = Vec<String>;

fn p(base: &P, more: &[&str]) -> P {
    let mut v = base.clone();
    v.extend(more.iter().map(|s| s.to_string()));
    v
}

/// V26: an actor's channel declarations (`channel` and `loader`), by name: the path of the body
/// each is in, and whether a loop encloses it.
fn channel_sites<'a>(nodes: &'a [Node], path: &P, in_loop: bool, out: &mut HashMap<&'a str, Vec<(P, bool)>>) {
    for (i, node) in nodes.iter().enumerate() {
        let pp = p(path, &[&i.to_string(), node.kind()]);
        match node {
            Node::Channel { name, .. } => out.entry(name.as_str()).or_default().push((path.clone(), in_loop)),
            Node::Loader { name, body, .. } => {
                out.entry(name.as_str()).or_default().push((path.clone(), in_loop));
                channel_sites(body, &p(&pp, &["body"]), in_loop, out);
            }
            Node::Loop { body, .. } => channel_sites(body, &p(&pp, &["body"]), true, out),
            Node::Parallel { body, .. } | Node::Phase { body, .. } | Node::Submit { body, .. } | Node::Answered { body, .. } | Node::Span { body, .. } => channel_sites(body, &p(&pp, &["body"]), in_loop, out),
            Node::Cond { then, otherwise, .. } => {
                channel_sites(then, &p(&pp, &["then"]), in_loop, out);
                if let Some(b) = otherwise {
                    channel_sites(b, &p(&pp, &["else"]), in_loop, out);
                }
            }
            Node::Answer { then, otherwise, .. } => {
                channel_sites(then, &p(&pp, &["then"]), in_loop, out);
                channel_sites(otherwise, &p(&pp, &["else"]), in_loop, out);
            }
            _ => {}
        }
    }
}

impl<'a> Checker<'a> {
    /// V20 (the fields each layout takes) and V21 (access) on one dataset (contract 0.8,
    /// `DESIGN_REVIEW.md` §3.72).
    fn layout_fields(&mut self, d: &Dataset, path: &P) {
        let has = [("samples_per_file", d.samples_per_file.is_some()), ("chunk", d.chunk.is_some()), ("slot", d.slot.is_some()), ("format", d.format.is_some())];
        let (need, may): (&[&str], &[&str]) = match d.layout {
            Layout::Whole => (&[], &[]),
            Layout::Chunked => (&["chunk"], &[]),
            Layout::Compound => (&["samples_per_file"], &["format"]),
            Layout::Array => (&["slot"], &[]),
        };
        let l = d.layout.name();
        for (k, present) in has {
            if need.contains(&k) && !present {
                self.err(path, format!("layout `{l}` needs `{k}` (V20)"));
            } else if present && !need.contains(&k) && !may.contains(&k) {
                self.err(&p(path, &[k]), format!("layout `{l}` takes no `{k}` (V20)"));
            }
        }
        // a pattern that does not parse is refused by `divisors`, with the parser's message, and
        // has no fields to judge here (RC1 review: it was also said to need an `{id}`)
        let parsed = crate::pattern::Pattern::parse(&d.pattern).ok();
        if let Some(pt) = &parsed {
            let fields = pt.field_names();
            match d.layout {
                Layout::Array if !fields.is_empty() => self.err(&p(path, &["pattern"]), "an `array` is one file: its pattern has no fields (V20)"),
                Layout::Chunked if !fields.contains(&"k") => self.err(&p(path, &["pattern"]), "a `chunked` dataset's pattern needs a `{k}` field (V20)"),
                Layout::Whole | Layout::Compound if fields.contains(&"k") => self.err(&p(path, &["pattern"]), "`{k}` names a chunk: only a `chunked` dataset has one (V20)"),
                Layout::Whole | Layout::Chunked | Layout::Compound if !fields.contains(&"id") => self.err(&p(path, &["pattern"]), "the pattern needs an `{id}` field (V20)"),
                _ => {}
            }
            // the run formats a dataset's names from `id` and `k` alone
            let mut others: Vec<&str> = fields.iter().copied().filter(|f| *f != "id" && *f != "k").collect();
            others.sort();
            others.dedup();
            for f in others {
                self.err(&p(path, &["pattern"]), format!("`{{{f}}}` is no field of a dataset: its names are formatted from `{{id}}` and, `chunked`, `{{k}}` (V20)"));
            }
        }
        if d.layout == Layout::Array && d.access != Access::Indexed {
            self.err(&p(path, &["access"]), "an `array` is `indexed`: its slots are looked up by position (V21)");
        }
        if d.access.consumed() && parsed.is_some_and(|pt| pt.dir_id_fields().iter().any(|f| matches!(f.op, Some((crate::pattern::FieldOp::Mod, _))))) {
            self.err(&p(path, &["pattern"]), "a consumed dataset's directories are `{id div D}` or none, never `mod`, so a subset of it is whole directories (V21)");
        }
    }

    /// V22 (contract 0.9, `DESIGN_REVIEW.md` §3.73): a dataset's inventory is a file directly
    /// in its root, of a consumed dataset, named so the pattern cannot produce it.
    fn inventory(&mut self, d: &Dataset, path: &P) {
        let Some(inv) = &d.inventory else { return };
        let ip = p(path, &["inventory"]);
        if !d.access.consumed() {
            self.err(&ip, "only a consumed dataset (`map` or `stream`) has an inventory: it stands in for the walk of a corpus the job draws from (V22)");
        }
        let n = inv.name.as_str();
        if n.is_empty() || n == "." || n == ".." || n.contains('/') || n.contains('{') || n.contains('}') {
            self.err(&p(&ip, &["name"]), format!("`{n}` is not a file name: the inventory lies directly in the dataset's root, its name a constant (V22)"));
        } else if n.starts_with(RESERVED_PREFIX) {
            self.err(&p(&ip, &["name"]), format!("`{n}` begins with `{RESERVED_PREFIX}`, reserved for the manifest (V13)"));
        } else if crate::pattern::Pattern::parse(&d.pattern).is_ok() && glob_component(&inventory_sibling(d), n) {
            self.err(&p(&ip, &["name"]), format!("`{n}` is a name the pattern `{}` can produce in the dataset's root (V22)", d.pattern));
        }
    }

    /// An error at a path of the spliced document (`ast::Groups`), named by the document's.
    fn err(&mut self, path: &P, msg: impl AsRef<str>) {
        let path = self.ast.groups.original(path);
        self.errors.push(format!("{}: {}: {}", self.ast.name, path.join("/"), msg.as_ref()));
    }

    /// The document's path of a spliced one, for a path a message names.
    fn shown(&self, path: &P) -> String {
        self.ast.groups.original(path).join("/")
    }

    /// V40 (contract 0.35): a group's name is an identifier, and names one group in the
    /// document, since it keys the draws in it. Its paths are the document's already.
    fn v40_groups(&mut self) {
        let mut first: HashMap<&str, &P> = HashMap::new();
        let name = &self.ast.name;
        for (g, at) in &self.ast.groups.named {
            let here = format!("{}/name", at.join("/"));
            if !is_ident(g) {
                self.errors.push(format!("{name}: {here}: not an identifier"));
            } else if let Some(f) = first.get(g.as_str()) {
                self.errors.push(format!("{name}: {here}: group `{g}` is named twice in the document (also {}); a group's name keys the draws in it (V40)", f.join("/")));
            } else {
                first.insert(g, at);
            }
        }
        for at in &self.ast.groups.unmeasured_staging {
            self.errors.push(format!("{name}: {}/staging: a group with no `measure` draws on no staging; `staging` is a measured part's (V36)", at.join("/")));
        }
        for at in &self.ast.groups.unmeasured_key {
            self.errors.push(format!("{name}: {}: a group with no `measure` has no instances to make one; `key` and `close` are a measured group's (V43)", at.join("/")));
        }
    }

    /// The document's `sites` (contract 0.40), and V45: under `binding`, a draw, `pick`, or
    /// `fresh` in a body is in a binding's value, which names its site. Its paths are the
    /// document's already (`sites::annotate` walks the document before the splice).
    fn v45_sites(&mut self) {
        let name = &self.ast.name;
        if let Some(s) = self.ast.sites.as_deref() {
            if !["path", "binding"].contains(&s) {
                self.errors.push(format!("{name}: sites: `{s}` is not one of path, binding"));
            }
        }
        let mut unbound: Vec<&(String, &str)> = self.ast.unbound.get().into_iter().flatten().collect();
        unbound.sort();
        for (at, what) in unbound {
            self.errors.push(format!("{name}: {at}: a `{what}` outside a binding's value: under `sites: \"binding\"` a draw's site is the name of the `let` or `array` whose value holds it, so bind it and read the name (V45)"));
        }
    }

    /// V26: a channel is the actor's, shared by its sub-actors, so one declared in a sub-actor
    /// would be declared by each of them, and which declaration replaced which depends on timing.
    fn declared_outside_forks(&mut self, kind: &str, pp: &P, st: &ActorState<'a>) {
        if st.fork_opens.is_some() {
            self.err(pp, format!("a `{kind}` inside a `parallel` or `loader` body: its channel is the actor's, shared by every sub-actor, so each sub-actor would declare it again over the others' and what it holds would depend on timing; declare it before the fork (V26)"));
        }
    }

    /// V26: a loader's workers run beside the actor, so a channel they put or take on that the
    /// actor declares again while they run (in a loop the loader is not declared again in, or
    /// at a second site) would be the old one or the new one as timing had it.
    /// A `take` there is refused outright (2026-10-15): the workers take beside each other and
    /// the actor, so which of them got which item, and whether the run finished, was timing.
    fn used_by_workers(&mut self, kind: &str, channel: &str, pp: &P, st: &ActorState<'a>) {
        if st.loader.is_some() && kind == "take" {
            self.err(pp, format!("a `take` on channel `{channel}` inside a `loader` body: the loader's workers run beside each other and the actor, so which of them took which item, and whether the run finished, would depend on timing; take in the actor, a loader's body only puts (V26)"));
            return;
        }
        let (Some((lname, lbody)), Some(sites)) = (&st.loader, st.sites.get(channel)) else { return };
        if sites.len() == 1 && (!sites[0].1 || (&sites[0].0 == lbody && st.sites.get(lname).map_or(0, |s| s.len()) == 1)) {
            return;
        }
        self.err(pp, format!("a `{kind}` on channel `{channel}` inside a `loader` body: the loader's workers run beside the actor, so the channel is declared at one site, outside every loop or next to a loader declared at one site; declared again while they run, which declaration a worker reached would depend on timing (V26)"));
    }

    fn run(&mut self) {
        let ast = self.ast;
        if let Some(bad) = version_error(ast, SINCE) {
            self.err(&vec!["ast".into()], bad);
        }
        self.v40_groups();
        self.v45_sites();
        if !is_ident(&ast.name) {
            self.err(&vec!["name".into()], "not an identifier");
        }
        let api = ast.posix.as_deref().map(|a| (a, crate::backend::Api::parse(a)));
        let cache = ast.cache.as_deref().map(|c| (c, crate::backend::Cache::parse(c)));
        if let Some((a, None)) = api {
            self.err(&vec!["posix".into()], format!("`{a}` is not one of {}", crate::backend::API_NAMES));
        }
        if let Some(s) = ast.s3.as_deref() {
            if crate::backend::S3Api::parse(s).is_none() {
                self.err(&vec!["s3".into()], format!("`{s}` is not one of {}", crate::backend::S3_NAMES));
            }
        }
        if let Some((c, None)) = cache {
            self.err(&vec!["cache".into()], format!("`{c}` is not one of {}", crate::backend::CACHE_NAMES));
        }
        if let (Some((_, Some(a))), Some((_, Some(c)))) = (api, cache) {
            if crate::backend::BackendKind::of(a, c).is_none() {
                self.err(&vec!["cache".into()], "`direct` under `mmap`: its reads are page faults on a mapping");
            }
        }
        // V2 (contract 0.32, brief item 85): the run's scale is the runner's; `tp` and `pp`, when
        // declared, an integer of default 1 that no flag sets
        for name in ["replicas", "gpus", "hosts", "host_ranks"] {
            if ast.params.contains_key(name) {
                self.err(&vec!["params".into(), name.into()], format!("`{name}` is reserved and set by the runner (V2)"));
            }
        }
        for name in ["tp", "pp"] {
            if let Some(p) = ast.params.get(name) {
                let one = matches!(p.default, Some(PValue::Scalar(Literal::Int(1))));
                if p.kind != Kind::Int || !one || p.cli != Some(false) {
                    self.err(&vec!["params".into(), name.into()], format!("`{name}` is reserved: declared, it is an integer of default 1 that no flag sets (`cli: false`) (V2)"));
                }
            }
        }
        if ast.actors.is_empty() {
            self.err(&vec!["actors".into()], "at least one actor");
        }
        for (pname, param) in &ast.params {
            let path = vec!["params".into(), pname.clone()];
            if !is_ident(pname) {
                self.err(&path, "not an identifier");
            }
            if let Some(u) = &param.unit {
                if !["bytes", "ns", "count", "ratio", "tokens", "none"].contains(&u.as_str()) {
                    self.err(&p(&path, &["unit"]), format!("unknown unit `{u}`"));
                }
            }
            // on a run, the value in effect: a given distribution is checked as the default is
            if let Some(v) = self.given.and_then(|g| g.get(pname.as_str())).or(param.default.as_ref()) {
                self.pvalue(v, &path);
            }
            // V28 (contract 0.11; a namespace, 0.12): a storage-reported value is read from the
            // storage of a declared dataset or namespace, one name saying which, and its
            // fallback is a request size
            if let Some(src) = &param.source {
                match (ast.datasets.contains_key(&src.of), ast.namespaces.contains_key(&src.of)) {
                    (false, false) => self.err(&p(&path, &["default", "of"]), format!("`{}` is not a declared dataset or namespace (V28)", src.of)),
                    (true, true) => self.err(&p(&path, &["default", "of"]), format!("`{}` is both a dataset and a namespace (V28)", src.of)),
                    _ => {}
                }
                if src.fallback < 1 {
                    self.err(&p(&path, &["default", "fallback"]), format!("{} is not a positive byte count (V28)", src.fallback));
                }
            }
        }
        // every rule after this one follows a `param` to its value; through a cycle it would
        // never return, so a document with one is judged no further
        if self.param_cycles() {
            return;
        }
        let mut roots: BTreeMap<String, &str> = BTreeMap::new();
        for (dname, d) in &ast.datasets {
            let path = vec!["datasets".into(), dname.clone()];
            if !is_ident(dname) {
                self.err(&path, "not an identifier");
            }
            let scope = Scope::new(HashSet::new());
            let mut st = ActorState::default();
            self.layout_fields(d, &path);
            self.inventory(d, &path);
            let f = d;
            self.distref(&f.size, &p(&path, &["size"]), &scope, &mut st);
            self.drawn(&f.size, &p(&path, &["size"]), &scope);
            if f.layout != Layout::Array {
                self.size_not_negative(&f.size, &p(&path, &["size"]));
            }
            self.expr(&f.count, &p(&path, &["count"]), &scope, &mut st, None);
            self.int(&f.count, &p(&path, &["count"]), &scope);
            for (k, e) in [("samples_per_file", &f.samples_per_file), ("chunk", &f.chunk), ("slot", &f.slot)] {
                if let Some(e) = e {
                    self.expr(e, &p(&path, &[k]), &scope, &mut st, None);
                    self.int(e, &p(&path, &[k]), &scope);
                }
            }
            if let Some(i) = &f.inventory {
                self.expr(&i.entry, &p(&path, &["inventory", "entry"]), &scope, &mut st, None);
                self.int(&i.entry, &p(&path, &["inventory", "entry"]), &scope);
            }
            if let Some(fm) = &f.format {
                if !is_ident(&fm.class) {
                    self.err(&p(&path, &["format", "class"]), "not an identifier");
                }
                if let Some(l) = &fm.framing {
                    let lp = p(&path, &["format", "framing"]);
                    for (k, e) in [
                        ("unit", &l.unit),
                        ("file_header", &l.file_header),
                        ("file_header_per_sample", &l.file_header_per_sample),
                        ("file_header_per_unit", &l.file_header_per_unit),
                        ("file_footer", &l.file_footer),
                        ("file_footer_per_sample", &l.file_footer_per_sample),
                        ("file_footer_per_unit", &l.file_footer_per_unit),
                        ("file_align", &l.file_align),
                        ("unit_header", &l.unit_header),
                        ("unit_header_per_sample", &l.unit_header_per_sample),
                        ("unit_footer", &l.unit_footer),
                        ("unit_footer_per_sample", &l.unit_footer_per_sample),
                        ("unit_align", &l.unit_align),
                    ] {
                        if let Some(e) = e {
                            self.expr(e, &p(&lp, &[k]), &scope, &mut st, None);
                            self.int(e, &p(&lp, &[k]), &scope);
                        }
                    }
                    if let Some(cols) = &l.columns {
                        if cols.is_empty() {
                            self.err(&p(&lp, &["columns"]), "at least one column");
                        }
                        let total: f64 = cols.iter().map(|c| c.weight).sum();
                        if cols.iter().any(|c| c.weight < 0.0) {
                            self.err(&p(&lp, &["columns"]), "negative weight");
                        } else if !cols.is_empty() && (total - 1.0).abs() > 1e-9 {
                            self.err(&p(&lp, &["columns"]), format!("weights sum to {total}, not 1: the sample's bytes must land somewhere once"));
                        }
                        for (i, c) in cols.iter().enumerate() {
                            let cp = p(&lp, &["columns", &i.to_string()]);
                            for (k, e) in [("header", &c.header), ("fixed", &c.fixed), ("row_header", &c.row_header), ("row_footer", &c.row_footer), ("row_align", &c.row_align), ("align", &c.align)] {
                                if let Some(e) = e {
                                    self.expr(e, &p(&cp, &[k]), &scope, &mut st, None);
                                    self.int(e, &p(&cp, &[k]), &scope);
                                }
                            }
                        }
                    }
                }
            }
            self.parquet_footer(f, &path);
            if f.pattern.is_empty() {
                self.err(&p(&path, &["pattern"]), "empty pattern");
            }
            self.reserved(&f.pattern, &path);
            let root = dataset_root(d);
            if let Some(other) = roots.get(&root) {
                self.err(&path, format!("shares root `{root}/` with dataset `{other}` (V13)"));
            }
            for (other, owner) in &roots {
                let (inner, outer) = if root.len() > other.len() { (&root, other) } else { (other, &root) };
                if inner != outer && (outer.is_empty() || inner.starts_with(&format!("{outer}/"))) {
                    self.err(&path, format!("root `{root}/` and root `{other}/` of dataset `{owner}` are nested (V13)"));
                }
            }
            roots.insert(root, dname);
        }
        let mut nroots: HashMap<String, (&str, bool, crate::ast::Protocol, bool)> = HashMap::new();
        for (nname, n) in &ast.namespaces {
            let path = vec!["namespaces".into(), nname.clone()];
            if !is_ident(nname) {
                self.err(&path, "not an identifier");
            }
            if n.fields.is_empty() {
                self.err(&p(&path, &["fields"]), "a namespace declares at least one field");
            }
            for f in n.fields.keys() {
                if !is_ident(f) {
                    self.err(&p(&path, &["fields", f]), "not an identifier");
                }
            }
            if let NsSize::Expr(e) = &n.size {
                let scope = Scope::new(n.fields.keys().map(|s| s.as_str()).collect());
                let mut st = ActorState::default();
                self.expr(e, &p(&path, &["size"]), &scope, &mut st, None);
                self.int(e, &p(&path, &["size"]), &scope);
            }
            if n.pattern.is_empty() {
                self.err(&p(&path, &["pattern"]), "empty pattern");
            }
            self.reserved(&n.pattern, &path);
            let nroot = namespace_root(&n.pattern);
            for (root, dname) in &roots {
                if !root.is_empty() && (&nroot == root || nroot.starts_with(&format!("{root}/"))) {
                    self.err(&path, format!("root `{nroot}/` lies inside dataset `{dname}`'s root `{root}/` (V13)"));
                }
            }
            // V14: namespaces sharing a root share its manifest, so they agree on `input`
            let inp = n.input.unwrap_or(false);
            let proto = n.protocol.unwrap_or_default();
            let state = n.state.unwrap_or(false);
            if let Some((other, oinp, oproto, ostate)) = nroots.get(&nroot) {
                if *oinp != inp {
                    self.err(&path, format!("shares root `{nroot}/` with namespace `{other}` but `input` differs (V14)"));
                }
                // V17: and a root is in one place, so they agree on `protocol`
                if *oproto != proto {
                    self.err(&path, format!("shares root `{nroot}/` with namespace `{other}` but `protocol` differs (V17)"));
                }
                // V42: a root's manifest is a state's or not
                if *ostate != state {
                    self.err(&path, format!("shares root `{nroot}/` with namespace `{other}` but `state` differs (V42)"));
                }
            } else {
                nroots.insert(nroot, (nname.as_str(), inp, proto, state));
            }
            // V42: a state is made by datagen and changed by the run, with its ages set by utimensat
            if state && inp {
                self.err(&path, "`state` with `input`: a state is made before the run and changed by it, an input only read (V42)".to_string());
            }
            if state && proto == Protocol::S3 {
                self.err(&path, "`state` on an object store: a state's files carry their ages in the plan, set with `utimensat`, which an object has no form of (V42)".to_string());
            }
            // V15: `same_run` compares this run with the writer's manifest, which only an input has
            if n.same_run.unwrap_or(false) && !inp {
                self.err(&path, "`same_run` without `input`: only an input namespace has a writer to compare with (V15)".to_string());
            }
            // V48 (contract 0.41): a declared content is an instance's, written by the run
            if let Some(c) = &n.content {
                if inp {
                    self.err(&path, "`content` on an `input` namespace, which this abstract never writes (V48)".to_string());
                }
                if state {
                    self.err(&path, "`content` on a `state` namespace, whose files `aeiou datagen` writes, not an instance (V48)".to_string());
                }
                if proto == Protocol::S3 {
                    self.err(&path, "`content` on an object store, whose objects are sent whole at `close` (V48)".to_string());
                }
                if !content_word(&c.word, ast, &n.fields) {
                    self.err(&p(&path, &["content", "word"]), "a content's word reads `word`, the instance (`actor`), the namespace's integer fields (`field`), parameters, and literals, by `add`, `sub`, `mul`, `div`, `mod`, `ceil_div`, `min`, `max`, and `neg` (V48)".to_string());
                }
            }
        }
        for (aname, a) in &ast.actors {
            let path = vec!["actors".into(), aname.clone()];
            if !is_ident(aname) {
                self.err(&path, "not an identifier");
            }
            let scope = Scope::new(HashSet::new());
            let mut st = ActorState::default();
            if let Some(c) = &a.count {
                self.expr(c, &p(&path, &["count"]), &scope, &mut st, None);
                self.int(c, &p(&path, &["count"]), &scope);
            }
            channel_sites(&a.body, &p(&path, &["body"]), false, &mut st.sites);
            st.planned = crate::ast::body_has_timeline(&a.body);
            self.body(&a.body, &p(&path, &["body"]), &scope, &mut st);
        }
        self.v6_one_consume();
        self.v19();
        self.v38_one_namespace();
        // V46 (contract 0.41): judged by `ast::parse` over the document as written
        for e in &ast.v46 {
            self.errors.push(format!("{}: {e}", ast.name));
        }
    }

    /// V38 (contract 0.33): every name an expression reads is bound by one statement in the
    /// document, across actors; where it may be read is V11's. The first binding found, in the
    /// order of the actors and of their statements, is kept and every later one refused. As
    /// `schema/check.py`'s `v38_one_namespace`.
    fn v38_one_namespace(&mut self) {
        fn walk<'b>(nodes: &'b [Node], path: &P, first: &mut HashMap<&'b str, P>, out: &mut Vec<(P, String, P)>) {
            fn bind<'b>(name: &'b str, at: &P, field: &[&str], first: &mut HashMap<&'b str, P>, out: &mut Vec<(P, String, P)>) {
                match first.get(name) {
                    Some(f) => out.push((p(at, field), name.to_string(), f.clone())),
                    None => {
                        first.insert(name, at.clone());
                    }
                }
            }
            for (i, node) in nodes.iter().enumerate() {
                let pp = p(path, &[&i.to_string(), node.kind()]);
                match node {
                    Node::Let { name, .. } => bind(name, &pp, &["name"], first, out),
                    Node::Loop { index, .. } | Node::Parallel { index, .. } | Node::Loader { index, .. } => bind(index, &pp, &["index"], first, out),
                    Node::Array { name, index, .. } => {
                        bind(index, &pp, &["index"], first, out);
                        bind(name, &pp, &["name"], first, out);
                    }
                    Node::Holds { keys, bind: b, .. } => {
                        bind(&keys.index, &pp, &["keys", "index"], first, out);
                        bind(b, &pp, &["bind"], first, out);
                    }
                    Node::Touch { keys, .. } => bind(&keys.index, &pp, &["keys", "index"], first, out),
                    Node::Store { keys, found, taken, .. } => {
                        bind(&keys.index, &pp, &["keys", "index"], first, out);
                        if let Some(f) = found {
                            bind(f, &pp, &["found"], first, out);
                        }
                        if let Some(t) = taken {
                            bind(t, &pp, &["taken"], first, out);
                        }
                    }
                    Node::Set { bind: b, .. } => bind(b, &pp, &["bind"], first, out),
                    Node::Answered { index, bind: b, .. } => {
                        bind(index, &pp, &["index"], first, out);
                        bind(b, &pp, &["bind"], first, out);
                    }
                    _ => {}
                }
                match node {
                    Node::Timeline { caches, body, .. } => {
                        for (c, cache) in caches.iter().enumerate() {
                            if let Some(o) = &cache.on_evict {
                                walk(&o.body, &p(&pp, &["caches", &c.to_string(), "on_evict", "body"]), first, out);
                            }
                        }
                        walk(body, &p(&pp, &["body"]), first, out);
                    }
                    Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Submit { body, .. } | Node::Answered { body, .. } | Node::Span { body, .. } => walk(body, &p(&pp, &["body"]), first, out),
                    Node::Cond { then, otherwise, .. } => {
                        walk(then, &p(&pp, &["then"]), first, out);
                        if let Some(b) = otherwise {
                            walk(b, &p(&pp, &["else"]), first, out);
                        }
                    }
                    Node::Answer { then, otherwise, .. } => {
                        walk(then, &p(&pp, &["then"]), first, out);
                        walk(otherwise, &p(&pp, &["else"]), first, out);
                    }
                    _ => {}
                }
            }
        }
        let (mut first, mut out) = (HashMap::new(), Vec::new());
        for (aname, a) in &self.ast.actors {
            walk(&a.body, &vec!["actors".to_string(), aname.clone(), "body".to_string()], &mut first, &mut out);
        }
        for (path, name, f) in out {
            let msg = format!("`{name}` is bound already, at {}: a name is bound once in a document (V38)", self.shown(&f));
            self.err(&path, msg);
        }
    }

    /// V6: a dataset is consumed in one place. A `consume` has no site: its sample is a
    /// function of the actor's number and the ordinals of its enclosing frames alone
    /// (`runner/REFERENCE.md` §2), so two `consume`s of one dataset (in one body, in sibling
    /// loops, or in two actors) meet at the same positions and return the same samples.
    /// A `consume` under a loop whose count varies with an enclosing loop repeats positions
    /// alike: the ordinal assumes fixed counts.
    fn v6_one_consume(&mut self) {
        let consumes = std::mem::take(&mut self.consumes);
        for (ds, paths) in &consumes {
            for (i, (path, varies)) in paths.iter().enumerate() {
                if let Some(lp) = varies {
                    self.err(path, format!("a `consume` of `{ds}` under a loop whose count varies with an enclosing loop ({}): its position is the row-major ordinal of the enclosing loops at fixed counts, so a count that varies repeats positions and draws the same samples, a reuse the job does not have; give the loop a fixed count (the most it can be, with a `cond`, the builder's `when`, inside to skip the rest) (V6)", self.shown(lp)));
                }
                if i > 0 {
                    self.err(path, format!("a second `consume` of `{ds}` (the first is at {}): `consume` has no site, so its sample depends only on the actor and the enclosing loop indices, and two of them draw the same samples, a reuse the job does not have; consume once and use the handle in each place, or put the one `consume` in an inner loop so each draw has its own position (V6)", self.shown(&paths[0].0)));
                }
            }
        }
    }

    /// V6: whether an expression can take another value at another iteration of an enclosing
    /// frame: it names a loop index (or `at`), a binding that varies, or draws inside a frame
    /// (a draw is keyed on the enclosing indices). Parameters and the actor number are fixed
    /// for an actor's walk. As `check.py`'s `varies`.
    fn varies(&self, e: &Expr, scope: &Scope<'a>) -> bool {
        let n = match e {
            Expr::Lit(_) => return false,
            Expr::Node(n) => n,
        };
        match &**n {
            ExprNode::Index(_) | ExprNode::At { .. } | ExprNode::Published(_) | ExprNode::Entry { .. } | ExprNode::Prev { .. } | ExprNode::Now(_) | ExprNode::DemandNow(_)
            | ExprNode::Cached(_) | ExprNode::Used(_) | ExprNode::Entries(_) | ExprNode::Victim(_) | ExprNode::Member(_)
            | ExprNode::Clock(_) | ExprNode::Word(_) | ExprNode::Field(_) => true,
            ExprNode::Ref(name) => scope.is_varying(name),
            ExprNode::Draw(_) => !scope.indices.is_empty(),
            ExprNode::Len(a) => scope.taken.contains(a.as_str()),
            ExprNode::Run { .. } | ExprNode::Below { .. } => true,
            ExprNode::Param(_) | ExprNode::Actor(_) | ExprNode::Sum(_) | ExprNode::Count(_) | ExprNode::Dirs(_) => false,
            ExprNode::Elem { array, index } => scope.taken.contains(array.as_str()) || self.varies(index, scope),
            ExprNode::Size(h) | ExprNode::Offset(h) | ExprNode::UnitIndex(h) | ExprNode::Units(h) | ExprNode::Chunks(h) => self.handle_varies(h, scope),
            ExprNode::Add(x) | ExprNode::Sub(x) | ExprNode::Mul(x) | ExprNode::Div(x) | ExprNode::Mod(x) | ExprNode::CeilDiv(x) | ExprNode::Min(x) | ExprNode::Max(x)
            | ExprNode::Eq(x) | ExprNode::Ne(x) | ExprNode::Lt(x) | ExprNode::Le(x) | ExprNode::Gt(x) | ExprNode::Ge(x) => x.iter().any(|e| self.varies(e, scope)),
            ExprNode::And(x) | ExprNode::Or(x) => x.iter().any(|e| self.varies(e, scope)),
            ExprNode::Neg(e) | ExprNode::Not(e) | ExprNode::SeqLen(e) => self.varies(e, scope),
            ExprNode::Cond(c) => self.varies(&c.test, scope) || self.exprlike_varies(&c.then, scope) || self.exprlike_varies(&c.otherwise, scope),
            // new blocks at every position, as a draw
            ExprNode::Fresh(f) => !scope.indices.is_empty() || self.varies(&f.n, scope),
            ExprNode::Shared { id: a, n: b } | ExprNode::Prefix([a, b]) | ExprNode::Cat([a, b]) => self.varies(a, scope) || self.varies(b, scope),
            ExprNode::ChunkKey { seq, chunk, per } => [seq, chunk, per].into_iter().any(|e| self.varies(e, scope)),
            ExprNode::Permute(pm) => [&pm.n, &pm.seed, &pm.at].into_iter().any(|e| self.varies(e, scope)),
            ExprNode::NameMatches(nm) => self.handle_varies(&nm.of, scope),
            ExprNode::Table(t) => t.exprs().into_iter().any(|e| self.varies(e, scope)) || t.arms().any(|v| self.exprlike_varies(v, scope)),
        }
    }

    fn exprlike_varies(&self, v: &ExprLike, scope: &Scope<'a>) -> bool {
        match v {
            ExprLike::Expr(e) => self.varies(e, scope),
            ExprLike::Dist(Dist::Const(e)) => self.varies(e, scope),
            ExprLike::Dist(_) => !scope.indices.is_empty(),
            ExprLike::Handle(h) => self.handle_varies(h, scope),
        }
    }

    fn handle_varies(&self, h: &Handle, scope: &Scope<'a>) -> bool {
        let opt = |e: &Option<Expr>| e.as_ref().map_or(false, |e| self.varies(e, scope));
        match h {
            Handle::Ref(name) => scope.is_varying(name),
            Handle::File(f) => opt(&f.id) || f.of.as_ref().map_or(false, |h| self.handle_varies(h, scope)) || opt(&f.chunk),
            Handle::Dir { id, .. } => self.varies(id, scope),
            Handle::Object { fields, .. } => fields.values().any(|e| self.varies(e, scope)),
            Handle::Consume(_) | Handle::Pick(_) => !scope.indices.is_empty(),
            Handle::Inventory(_) => false,
            Handle::Unit(u) => self.handle_varies(&u.of, scope) || opt(&u.index),
            Handle::Column(c) => self.handle_varies(&c.of, scope) || self.varies(&c.index, scope),
        }
    }

    /// V19: the abstract declares an API only for a protocol it has names on, and an abstract
    /// with both declares APIs of one scheduling (event-driven or a thread per actor),
    /// defaults counted (`DESIGN_REVIEW.md` §3.65).
    fn v19(&mut self) {
        let ast = self.ast;
        let used = protocols(ast, self.traces);
        if ast.s3.is_some() && !used.s3 {
            self.err(&vec!["s3".into()], "declared, but no dataset or namespace is `protocol: s3` (V19)");
        }
        for (key, v) in [("posix", &ast.posix), ("cache", &ast.cache)] {
            if v.is_some() && !used.posix {
                self.err(&vec![key.into()], "declared, but every dataset and namespace is `protocol: s3` (V19)");
            }
        }
        if used.posix && used.s3 {
            let (Ok(b), Ok(s)) = (crate::backend::declared(ast), crate::backend::declared_s3(ast)) else { return };
            if b.event_loop() != s.event_loop() {
                self.err(
                    &vec![if ast.s3.is_some() { "s3" } else { "posix" }.into()],
                    format!("posix `{}` and s3 `{}`: one is event-driven and the other a thread per actor; an abstract with both protocols declares APIs of one kind (V19)", b.api.name(), s.name()),
                );
            }
        }
    }

    /// V9: a Parquet file names its columns in its footer, once and once a row group, so names too
    /// long for the footer the framing holds make a dataset no writer can. Judged by the least the
    /// footer takes (a file of empty samples), where the framing's numbers are literals; `aeiou
    /// datagen` judges the files' own (2026-12-30, RC4; as `schema/check.py`).
    fn parquet_footer(&mut self, f: &Dataset, path: &P) {
        let Some(l) = f.format.as_ref().filter(|fm| fm.class == "parquet").and_then(|fm| fm.framing.as_ref()) else { return };
        let Some(columns) = l.writer.as_ref().and_then(|w| w.get("columns")).and_then(|c| c.as_array()).filter(|c| !c.is_empty()) else { return };
        let Some(columns) = columns.iter().map(|c| match c.as_array().map(Vec::as_slice) {
            Some([n, t]) => Some((n.as_str()?, t.as_str()?)),
            _ => None,
        }).collect::<Option<Vec<_>>>() else { return };
        let int = |e: &Option<Expr>, absent: Option<i64>| match e {
            None => absent,
            Some(Expr::Lit(Literal::Int(v))) if (0..1 << 31).contains(v) => Some(*v),
            Some(_) => None,
        };
        let spf = int(&f.samples_per_file, None);
        let (Some(spf), Some(unit)) = (spf.filter(|n| *n > 0), int(&l.unit, spf).filter(|n| *n > 0)) else { return };
        let (Some(footer), Some(per_sample), Some(per_unit)) = (int(&l.file_footer, Some(0)), int(&l.file_footer_per_sample, Some(0)), int(&l.file_footer_per_unit, Some(0))) else { return };
        let units = (spf + unit - 1) / unit;
        let n = columns.len() as i64;
        let names: i64 = columns.iter().map(|(n, _)| n.len() as i64).sum();
        let of = |ts: &[&str]| columns.iter().filter(|(_, t)| ts.contains(t)).count() as i64;
        let least = 70 + 9 * n + names + 9 * of(&["int8", "int16", "uint8"]) + units * (11 + 33 * n + names + 8 * of(&["binary"]));
        let held = (footer + per_sample * spf + per_unit * units - 8).max(0);
        if least > held {
            self.err(
                &p(path, &["format", "framing", "writer", "columns"]),
                format!("the Parquet footer takes {least} bytes or more, the column names in it {} times, and the framing holds {held}: shorter names (V9)", 1 + units),
            );
        }
    }

    fn reserved(&mut self, pattern: &str, path: &P) {
        for comp in pattern.split('/') {
            if comp.starts_with(RESERVED_PREFIX) {
                self.err(path, format!("path component `{comp}` begins with `{RESERVED_PREFIX}`, reserved for the manifest (V13)"));
            }
        }
        self.divisors(pattern, &p(path, &["pattern"]));
    }

    /// V23 (contract 0.10, `DESIGN_REVIEW.md` §3.75): a divisor named in a pattern
    /// (`{id div files_per_directory}`) is a declared parameter whose kind is an integer (its
    /// default's, or, required, its `kind`; contract 0.11).
    fn divisors(&mut self, pattern: &str, path: &P) {
        let pt = match crate::pattern::Pattern::parse(pattern) {
            Ok(pt) => pt,
            Err(e) => return self.err(path, e.to_string()),
        };
        for name in pt.params() {
            match self.ast.params.get(name).map(|p| p.kind) {
                Some(Kind::Int) => {}
                Some(_) => self.err(path, format!("divisor `{name}` is a parameter whose kind is not an integer (V23)")),
                None => self.err(path, format!("divisor `{name}` is not a declared parameter (V23)")),
            }
        }
    }

    fn pvalue(&mut self, v: &'a PValue, path: &P) {
        match v {
            PValue::Array(a) => {
                for (i, x) in a.iter().enumerate() {
                    self.pvalue(x, &p(path, &[&i.to_string()]));
                }
            }
            PValue::Dist(d) => {
                let scope = Scope::new(HashSet::new());
                let mut st = ActorState::default();
                self.dist(d, path, &scope, &mut st);
            }
            PValue::Scalar(_) => {}
        }
    }

    // ---- statements ----

    fn body(&mut self, nodes: &'a [Node], path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>) {
        self.body_scope(nodes, path, scope, st);
    }

    /// A measured group's body, transparent to scope (V40): walked as a body, then what it bound
    /// joins the enclosing body's level, read after the group as a group of structure's is.
    fn body_into(&mut self, nodes: &'a [Node], path: &P, scope: &mut Scope<'a>, st: &mut ActorState<'a>) {
        let inner = self.body_scope(nodes, path, scope, st);
        let top = |v: &Vec<_>| v.len() - 1;
        let (b, k) = (top(&scope.bindings), top(&inner.bindings));
        let ib = inner.bindings[k].clone();
        scope.bindings[b].extend(ib);
        let iv = inner.varying[k].clone();
        scope.varying[b].extend(iv);
        let ik = inner.kinds[k].clone();
        scope.kinds[b].extend(ik);
        let ir = inner.reads[k].clone();
        scope.reads[b].extend(ir);
        scope.arrays.extend(inner.arrays);
        scope.taken.extend(inner.taken);
        scope.sets.extend(inner.sets);
        scope.here.extend(inner.here);
        scope.unpositional.extend(inner.unpositional);
    }

    fn body_scope(&mut self, nodes: &'a [Node], path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>) -> Scope<'a> {
        let mut scope = scope.child();
        *scope.loop_body.last_mut().unwrap() = std::mem::take(&mut st.loop_next);
        scope.forward = HashSet::new();
        arrays_of(nodes, &mut scope.here);
        for n in nodes {
            if let Node::Let { name, value } = n {
                if !scope.forward.insert(name.as_str()) {
                    scope.twice.insert(name.as_str());
                }
                if let Some(rule) = unpositional(value, &scope.here) {
                    scope.unpositional.insert(name.as_str(), rule);
                }
            }
        }
        for (i, node) in nodes.iter().enumerate() {
            let kind = node.kind();
            let pp = p(path, &[&i.to_string(), kind]);
            if !node.is_control() {
                *self.ops.entry(kind).or_insert(0) += 1;
            }
            if let Node::Open { file, flags, .. } = node {
                self.closed_later(file, flags, &nodes[i + 1..], &pp, &scope);
            }
            // V30: what a planned run does not carry out around an actor's timeline: anything that
            // waits on another actor or a worker, reads the run's clock, or is measured
            if st.planned && st.timeline.is_none() {
                let what = match node {
                    Node::Span { .. } => Some("measured group".to_string()),
                    Node::Loader { .. } | Node::Channel { .. } | Node::Put { .. } | Node::Take { .. } | Node::Barrier { .. } | Node::Trace { .. } | Node::Hook { .. } | Node::Emit { .. } => Some(format!("`{kind}`")),
                    _ => None,
                };
                if let Some(what) = what {
                    self.err(&pp, format!("a {what} in an actor that has a timeline: around its timeline a planned run only issues the actor's ops and computes, one at a time (V30)"));
                }
            }
            self.node(node, &pp, &mut scope, st);
        }
        scope
    }

    // V18: an object is made by the `close` that sends its upload, so an s3 name opened for
    // writing is closed by a later op of the same body, on the same handle, before an `open`
    // of it again or a `let` of a name it reads: a close in a nested body may not run, and an
    // upload never closed would be discarded
    fn closed_later(&mut self, file: &'a Handle, flags: &[OpenFlag], rest: &[Node], pp: &P, scope: &Scope<'a>) {
        if !flags.contains(&OpenFlag::WRONLY) {
            return;
        }
        let Some(ns) = self.object_store_namespace(file, scope) else { return };
        let h = format!("{file:?}");
        for n in rest {
            match n {
                Node::Close(c) if format!("{:?}", c.file) == h => return,
                Node::Open { file, .. } if format!("{file:?}") == h => break,
                Node::Let { name, .. } if h.contains(&format!("Ref({name:?})")) || h.contains(&format!("At {{ name: {name:?}")) => break,
                _ => {}
            }
        }
        self.err(&p(pp, &["file"]), format!("open for writing on namespace `{ns}`, declared `protocol: s3`, with no close of that handle later in the same body (before it is opened again or a name it reads is bound again): an object is made by one upload that its close sends, so an upload never closed would be discarded (V18)"));
    }

    fn node(&mut self, node: &'a Node, pp: &P, scope: &mut Scope<'a>, st: &mut ActorState<'a>) {
        match node {
            Node::Let { name, value } => {
                if !is_ident(name) {
                    self.err(&p(pp, &["name"]), "not an identifier");
                }
                self.exprlike(value, &p(pp, &["value"]), scope, st, Some(name));
                let varies = self.exprlike_varies(value, scope);
                let kind = self.like_kind(value, scope);
                // an alias (`{ref: g}`) is bound to what `g` is here, as the run binds it: the
                // rules that follow a binding to its handle or distribution (V3, V12, V14, V18)
                // read through it (RC1 review: they stopped at it, so a write through an alias
                // of a dataset handle passed), and a later `let` of `g` changes nothing, nor
                // makes a cycle to follow (one made `aeiou check` spin forever)
                let bound = match value {
                    ExprLike::Expr(Expr::Node(n)) => match n.as_ref() {
                        ExprNode::Ref(target) => scope.lookup(target).unwrap_or(value),
                        _ => value,
                    },
                    _ => value,
                };
                let reads = self.may_name(value, scope);
                scope.bind(name, bound, varies, kind, reads);
                match unpositional(value, &scope.here) {
                    Some(rule) => scope.unpositional.insert(name.as_str(), rule),
                    None => scope.unpositional.remove(name.as_str()),
                };
            }
            Node::Loop { index, from, to, step, body } => {
                if !is_ident(index) {
                    self.err(&p(pp, &["index"]), "not an identifier");
                }
                for (k, e) in [("from", from.as_ref()), ("to", Some(to)), ("step", step.as_ref())] {
                    if let Some(e) = e {
                        self.expr(e, &p(pp, &[k]), scope, st, None);
                        self.int(e, &p(pp, &[k]), scope);
                    }
                }
                let nonneg = from.as_ref().map_or(true, |e| self.at_least(e, 0, scope));
                let varies = [from.as_ref(), Some(to), step.as_ref()].into_iter().flatten().any(|e| self.varies(e, scope));
                let inner = scope.with_index(index, nonneg, varies.then(|| pp.clone()));
                let fed = st.under_fed([from.as_ref(), Some(to), step.as_ref()].into_iter().flatten());
                st.loop_next = true;
                st.loops += 1;
                self.body(body, &p(pp, &["body"]), &inner, st);
                st.loops -= 1;
                st.fed_by = fed;
            }
            Node::Parallel { index, width, from, step, join, body } => {
                if !is_ident(index) {
                    self.err(&p(pp, &["index"]), "not an identifier");
                }
                // the index's values, `from + step × k` (contract 0.31)
                for (k, e) in [("from", from), ("step", step)] {
                    if let Some(e) = e {
                        self.expr(e, &p(pp, &[k]), scope, st, None);
                        self.int(e, &p(pp, &[k]), scope);
                    }
                }
                if *join == Some(false) && st.timeline.is_none() {
                    self.err(&p(pp, &["join"]), "a `parallel` not joined outside a timeline: only a timeline's lanes may run on without their parent waiting (V30)");
                }
                self.expr(width, &p(pp, &["width"]), scope, st, None);
                self.int(width, &p(pp, &["width"]), scope);
                if st.timeline.is_some() {
                    self.at_most(width, &p(pp, &["width"]), MAX_MEMBERS, |n| lanes_past(index, n));
                }
                let nonneg = from.as_ref().map_or(true, |e| self.at_least(e, 0, scope));
                let inner = scope.with_index(index, nonneg, self.varies(width, scope).then(|| pp.clone())).forked();
                let fed = st.under_fed([Some(width), from.as_ref(), step.as_ref()].into_iter().flatten());
                let outer = st.fork_opens.replace(Vec::new());
                self.body(body, &p(pp, &["body"]), &inner, st);
                st.fork_opens = outer;
                st.fed_by = fed;
            }
            Node::Loader { .. } | Node::Channel { .. } | Node::Put { .. } | Node::Take { .. } | Node::Barrier { .. } | Node::Trace { .. } if st.timeline.is_some() => {
                self.err(pp, format!("a `{}` inside a timeline: its lanes are planned, never waiting on one another but by a joined `parallel` (V30)", node.kind()));
            }
            // V46, V47 (contract 0.41): a run issues a lane's ops at their planned times
            Node::Hook { .. } | Node::Emit { .. } if st.timeline.is_some() => {
                let (art, rule) = if matches!(node, Node::Emit { .. }) { ("an", "V46") } else { ("a", "V47") };
                self.err(pp, format!("{art} `{}` inside a timeline: a run issues a lane's ops at their planned times, so neither a callout nor a reading of the run's clock stands among them ({rule})", node.kind()));
            }
            Node::Hook { name, .. } => {
                if !HOOKS.contains(&name.as_str()) {
                    self.err(pp, format!("hook `{name}`: no such hook; this contract's are {} (V47)", HOOKS.iter().map(|h| format!("`{h}`")).collect::<Vec<_>>().join(", ")));
                }
            }
            Node::Emit { name, value, .. } => {
                if !is_ident(name) {
                    self.err(&p(pp, &["name"]), "not an identifier");
                }
                self.expr(value, &p(pp, &["value"]), scope, st, None);
                self.int(value, &p(pp, &["value"]), scope);
            }
            Node::Loader { name, index, workers, prefetch, batches, body, .. } => {
                if !is_ident(name) {
                    self.err(&p(pp, &["name"]), "not an identifier");
                }
                if !is_ident(index) {
                    self.err(&p(pp, &["index"]), "not an identifier");
                }
                for (k, e) in [("workers", workers), ("prefetch", prefetch), ("batches", batches)] {
                    self.expr(e, &p(pp, &[k]), scope, st, None);
                    self.int(e, &p(pp, &[k]), scope);
                }
                self.declared_outside_forks("loader", pp, st);
                st.channels.insert(name);
                let inner = scope.with_index(index, true, self.varies(batches, scope).then(|| pp.clone())).forked();
                let outer = st.fork_opens.replace(Vec::new());
                let outer_loader = st.loader.replace((name.as_str(), pp[..pp.len() - 2].to_vec()));
                self.body(body, &p(pp, &["body"]), &inner, st);
                st.fork_opens = outer;
                st.loader = outer_loader;
            }
            Node::Channel { name, capacity, .. } => {
                if !is_ident(name) {
                    self.err(&p(pp, &["name"]), "not an identifier");
                }
                self.expr(capacity, &p(pp, &["capacity"]), scope, st, None);
                self.int(capacity, &p(pp, &["capacity"]), scope);
                self.declared_outside_forks("channel", pp, st);
                st.channels.insert(name);
            }
            Node::Put { channel, seq } => {
                if !st.channels.contains(channel.as_str()) {
                    self.err(pp, format!("channel `{channel}` not declared"));
                }
                self.used_by_workers("put", channel, pp, st);
                self.expr(seq, &p(pp, &["seq"]), scope, st, None);
                self.int(seq, &p(pp, &["seq"]), scope);
            }
            Node::Take { channel } => {
                if !st.channels.contains(channel.as_str()) {
                    self.err(pp, format!("channel `{channel}` not declared"));
                }
                self.used_by_workers("take", channel, pp, st);
            }
            Node::Barrier { scope: s } => {
                if s != "global" && s != "host" && !is_ident(s) {
                    self.err(&p(pp, &["scope"]), "not `global`, `host`, or an identifier");
                }
            }
            Node::Compute { ns, recompute } => {
                self.expr(ns, &p(pp, &["ns"]), scope, st, None);
                self.int(ns, &p(pp, &["ns"]), scope);
                // contract 0.37: in a timeline the demand part moves the demand clock, so it is
                // the demand's; what follows the run goes in `recompute`
                if st.timeline.is_some() {
                    if let Some(what) = fed_read(ns, &st.fed) {
                        self.err(&p(pp, &["ns"]), format!("reads {what}, which follows the run: a `compute`'s `ns` in a timeline is its demand part, the same for every system under test; what follows the run is its `recompute` (V41)"));
                    }
                    if let (Some(what), false) = (&st.fed_by, matches!(ns, Expr::Lit(Literal::Int(0)))) {
                        self.err(pp, format!("under a condition, bound, or width that reads {what}, which follows the run: a `compute`'s `ns` in a timeline is its demand part, the same for every system under test; one of `ns` 0 with a `recompute` may stand there (V41)"));
                    }
                }
                if let Some(r) = recompute {
                    let rp = p(pp, &["recompute"]);
                    if st.timeline.is_none() {
                        self.err(&rp, "recompute: outside a timeline, where no clock is the demand's (V41)");
                    }
                    self.expr(r, &rp, scope, st, None);
                    self.int(r, &rp, scope);
                }
            }
            Node::Cond { test, then, otherwise } => {
                self.expr(test, &p(pp, &["if"]), scope, st, None);
                self.typed(test, &p(pp, &["if"]), scope, "a condition", NOT_CONDITION);
                let fed = st.under_fed([test]);
                let before = st.walked;
                self.body(then, &p(pp, &["then"]), scope, st);
                let after = std::mem::replace(&mut st.walked, before);
                if let Some(b) = otherwise {
                    self.body(b, &p(pp, &["else"]), scope, st);
                }
                st.walked |= after;
                st.fed_by = fed;
            }
            Node::Phase { name, body } => {
                self.expr(name, &p(pp, &["name"]), scope, st, None);
                self.typed(name, &p(pp, &["name"]), scope, "an integer or a string", NOT_NAME);
                self.body(body, &p(pp, &["body"]), scope, st);
            }
            Node::Submit { workers, join, body } => {
                if *join && st.timeline.is_some() && st.span.is_none() {
                    self.err(pp, "submit: `join` outside a measured group, which is what waits for the body (V36)");
                }
                match &st.timeline {
                    None => self.err(pp, "submit: outside a timeline, where nothing is planned (V36)"),
                    Some((t, _)) if !st.workers.contains(workers.as_str()) => {
                        self.err(pp, format!("submit: timeline `{t}` declares no workers `{workers}` (V36)"));
                    }
                    _ => {}
                }
                let bp = p(pp, &["body"]);
                let mut bans = Vec::new();
                evict_bans(body, &bp, &mut bans);
                for (bp2, what) in bans {
                    self.err(&bp2, format!("a `{what}` in a `submit` body, which only issues its ops on a worker lane (V36)"));
                }
                let outer = st.span.take();
                st.op_body = Some(("a `submit` body", "V36"));
                self.body(body, &bp, scope, st);
                st.op_body = None;
                st.span = outer;
            }
            Node::Span { name, staging, key, close, body } => {
                if !is_ident(name) {
                    self.err(&p(pp, &["measure"]), "not an identifier");
                }
                // contract 0.39: a keyed measured group's instances on a lane are one by `key`, the
                // one whose `close` holds ending it; both the demand's, read where it begins
                match (key, close) {
                    (None, None) => {}
                    (Some(k), Some(c)) => {
                        if st.timeline.is_none() {
                            self.err(pp, format!("measured group `{name}`: `key` and `close` outside a timeline, whose lanes alone make one instance of several (V43)"));
                        }
                        let (kp, cp) = (p(pp, &["key"]), p(pp, &["close"]));
                        self.expr(k, &kp, scope, st, None);
                        self.int(k, &kp, scope);
                        self.expr(c, &cp, scope, st, None);
                        self.typed(c, &cp, scope, "a condition", NOT_CONDITION);
                        for (e, at, what) in [(k, &kp, "key"), (c, &cp, "close")] {
                            if let Some(r) = fed_read(e, &st.fed) {
                                self.err(at, format!("reads {r}, which follows the run: a measured group's `{what}` says which requests are one, the demand's, the same for every system under test (V43)"));
                            }
                        }
                    }
                    _ => self.err(pp, format!("measured group `{name}`: `key` and `close` go together: the instances of one key are one until the one that closes it (V43)")),
                }
                match (&st.timeline, staging) {
                    (None, Some(_)) => self.err(pp, format!("measured group `{name}`: `staging` names a timeline's workers, and no timeline encloses it (V36)")),
                    (Some((t, _)), Some(w)) if !st.workers.contains(w.as_str()) => {
                        self.err(pp, format!("measured group `{name}`: timeline `{t}` declares no workers `{w}` (V36)"));
                    }
                    _ => {}
                }
                let bp = p(pp, &["body"]);
                let mut bans = Vec::new();
                if st.timeline.is_none() {
                    // contract 0.24: outside a timeline, the elapsed time of its own ops
                    span_bans_outside(body, &bp, &mut bans);
                    for (bp2, what) in bans {
                        self.err(&bp2, format!("a `{what}` in measured group `{name}`: outside a timeline it measures its own ops and a joined `parallel`'s, never compute or a wait on another actor (V36)"));
                    }
                } else {
                    span_bans(body, &bp, &mut bans);
                    for (bp2, what) in bans {
                        self.err(&bp2, format!("a `{what}` in measured group `{name}`: it measures a lane's own time, never a fork of it (V36)"));
                    }
                }
                let outer = st.span.replace(name.as_str());
                self.body_into(body, &bp, scope, st);
                st.span = outer;
                // an `answered` stands in the span's body and binds where the span stands (V39)
                for (i, n) in body.iter().enumerate() {
                    match n {
                        Node::Answered { bind, .. } => {
                            scope.arrays.insert(bind);
                            scope.taken.insert(bind);
                            scope.sets.insert(bind);
                        }
                        _ => {
                            let mut deep = Vec::new();
                            nested_answered(std::slice::from_ref(n), &p(&bp, &[]), i, &mut deep);
                            for dp in deep {
                                self.err(&dp, format!("answered: in a loop or a condition of measured group `{name}`; it stands in the group's body, and binds where the group stands (V39)"));
                            }
                        }
                    }
                }
            }
            Node::Trace { sha256, .. } => {
                self.traces = true;
                if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                    self.err(&p(pp, &["sha256"]), "not a lowercase hex sha256");
                }
            }
            Node::Timeline { name, caches, resources, workers, order, window, body, .. } => {
                if let Some(w) = window {
                    for (k, e) in [("history", w.history.as_ref()), ("warmup", Some(&w.warmup)), ("measured", Some(&w.measured))] {
                        let Some(e) = e else { continue };
                        let fp = p(pp, &["window", k]);
                        if let Some(r) = plan_reads(e, None) {
                            self.err(&fp, format!("its window's `{k}` reads `{r}`; it reads only parameters and literals (V41)"));
                            continue;
                        }
                        self.expr(e, &fp, scope, st, None);
                        self.int(e, &fp, scope);
                    }
                }
                if !is_ident(name) {
                    self.err(&p(pp, &["name"]), "not an identifier");
                }
                if let Some((outer, _)) = &st.timeline {
                    self.err(pp, format!("a timeline inside timeline `{outer}`: lanes are planned in one timeline at a time (V30)"));
                    return;
                }
                // a run numbers an actor's lanes once, and ends each once
                if st.loops > 0 || st.fork_opens.is_some() {
                    self.err(pp, "a timeline in a `loop`, a `parallel`, or a `loader`: an actor walks one timeline, once (V30)");
                } else if st.walked {
                    self.err(pp, "a second timeline in one actor: an actor walks one timeline, once (V30)");
                }
                st.walked = true;
                st.caches.clear();
                let mut on_evict: Vec<(&'a [Node], P)> = Vec::new();
                // declared to the timeline's body only once every one is checked: a capacity or
                // an order reads no cache, and a rule its own alone
                let mut declared: HashMap<&'a str, (CacheUnit, Full)> = HashMap::new();
                for (i, t) in caches.iter().enumerate() {
                    let tp = p(pp, &["caches", &i.to_string()]);
                    if !is_ident(&t.name) {
                        self.err(&p(&tp, &["name"]), "not an identifier");
                    }
                    if declared.contains_key(t.name.as_str()) {
                        self.err(&tp, format!("cache `{}` declared twice (V33)", t.name));
                        continue;
                    }
                    if t.capacity.is_none() {
                        if t.order.is_some() {
                            self.err(&tp, format!("cache `{}`: an `order` with no `capacity`, so nothing is ever evicted (V33)", t.name));
                        }
                        if t.full != Full::Skip {
                            self.err(&tp, format!("cache `{}`: `full` `{}` with no `capacity`, so it is never full (V33)", t.name, t.full.name()));
                        }
                    }
                    if t.order.as_ref().is_some_and(|o| o.is_empty()) {
                        self.err(&p(&tp, &["order"]), format!("cache `{}`: an empty `order` (V33)", t.name));
                    }
                    if let Some(e) = &t.capacity {
                        self.expr(e, &p(&tp, &["capacity"]), scope, st, None);
                        self.int(e, &p(&tp, &["capacity"]), scope);
                    }
                    if let Some(e) = &t.count {
                        let cp = p(&tp, &["count"]);
                        if let Some(r) = plan_reads(e, None) {
                            self.err(&cp, format!("cache `{}`: its `count` reads `{r}`; a count reads only parameters and literals (V33)", t.name));
                        } else {
                            self.expr(e, &cp, scope, st, None);
                            self.int(e, &cp, scope);
                            self.at_most(e, &cp, MAX_MEMBERS, |n| members_past("cache", &t.name, n));
                        }
                    }
                    for (o, e) in t.order.iter().flatten().enumerate() {
                        let op = p(&tp, &["order", &o.to_string()]);
                        if let Some(k) = order_reads(e) {
                            self.err(&op, format!("cache `{}`: its `order` reads `{k}`; an order reads only parameters, literals, and `cached` (V33)", t.name));
                            continue;
                        }
                        st.in_order = true;
                        self.expr(e, &op, scope, st, None);
                        st.in_order = false;
                        self.int(e, &op, scope);
                    }
                    if let Some(ev) = &t.evict {
                        let ep = p(&tp, &["evict"]);
                        if t.capacity.is_none() {
                            self.err(&tp, format!("cache `{}`: `evict` with no `capacity` (V33)", t.name));
                        }
                        if t.order.is_none() {
                            self.err(&tp, format!("cache `{}`: `evict` with no `order`, so it has no victims (V33)", t.name));
                        }
                        if t.full == Full::Wait {
                            self.err(&tp, format!("cache `{}`: `evict` with `full` `wait`; a timed cache's room comes at its ticks, not at a release (V33)", t.name));
                        }
                        for (k, e, also) in [("every", &ev.every, None), ("when", &ev.when, Some("used")), ("count", &ev.count, Some("used"))] {
                            let fp = p(&ep, &[k]);
                            if let Some(r) = plan_reads(e, also) {
                                let what = if also.is_some() { "parameters, literals, and its own `used` and `entries`" } else { "parameters and literals" };
                                self.err(&fp, format!("cache `{}`: its `evict` `{k}` reads `{r}`; it reads only {what} (V33)", t.name));
                                continue;
                            }
                            st.in_evict = Some(t.name.as_str());
                            self.expr(e, &fp, scope, st, None);
                            st.in_evict = None;
                            if k == "when" {
                                self.typed(e, &fp, scope, "a condition", NOT_CONDITION);
                            } else {
                                self.int(e, &fp, scope);
                            }
                        }
                    }
                    if let Some(oe) = &t.on_evict {
                        let op = p(&tp, &["on_evict"]);
                        if t.order.is_none() {
                            self.err(&tp, format!("cache `{}`: `on_evict` with no `order`, so nothing is evicted (V35)", t.name));
                        }
                        let lp = p(&op, &["lanes"]);
                        if let Some(r) = plan_reads(&oe.lanes, None) {
                            self.err(&lp, format!("cache `{}`: its `on_evict` `lanes` reads `{r}`; it reads only parameters and literals (V35)", t.name));
                        } else {
                            self.expr(&oe.lanes, &lp, scope, st, None);
                            self.int(&oe.lanes, &lp, scope);
                        }
                        let bp = p(&op, &["body"]);
                        let mut bans = Vec::new();
                        evict_bans(&oe.body, &bp, &mut bans);
                        for (bp2, what) in bans {
                            self.err(&bp2, format!("a `{what}` in an `on_evict` body, which only issues the victim's ops at its tick (V35)"));
                        }
                        if t.evict.is_none() && crate::ast::any_node(&oe.body, &|n| matches!(n, Node::Keep { .. })) {
                            self.err(&op, format!("cache `{}`: a `keep` in its `on_evict` body, and no timed `evict` to take the victim again (V39)", t.name));
                        }
                        on_evict.push((&oe.body, bp));
                    }
                    declared.insert(t.name.as_str(), (t.unit, t.full));
                }
                st.caches = declared;
                st.resources.clear();
                for (i, r) in resources.iter().enumerate() {
                    let rp = p(pp, &["resources", &i.to_string()]);
                    if !is_ident(&r.name) {
                        self.err(&p(&rp, &["name"]), "not an identifier");
                    }
                    if !st.resources.insert(r.name.as_str()) {
                        self.err(&rp, format!("resource `{}` declared twice (V34)", r.name));
                    }
                    self.expr(&r.capacity, &p(&rp, &["capacity"]), scope, st, None);
                    self.int(&r.capacity, &p(&rp, &["capacity"]), scope);
                    if let Some(e) = &r.count {
                        let cp = p(&rp, &["count"]);
                        if let Some(x) = plan_reads(e, None) {
                            self.err(&cp, format!("resource `{}`: its `count` reads `{x}`; a count reads only parameters and literals (V34)", r.name));
                        } else {
                            self.expr(e, &cp, scope, st, None);
                            self.int(e, &cp, scope);
                            self.at_most(e, &cp, MAX_MEMBERS, |n| members_past("resource", &r.name, n));
                        }
                    }
                }
                st.workers.clear();
                for (i, w) in workers.iter().enumerate() {
                    let wp = p(pp, &["workers", &i.to_string()]);
                    if !is_ident(&w.name) {
                        self.err(&p(&wp, &["name"]), "not an identifier");
                    }
                    if !st.workers.insert(w.name.as_str()) {
                        self.err(&wp, format!("workers `{}` declared twice (V36)", w.name));
                    }
                    for (k, e) in [("lanes", &w.lanes), ("staging", &w.staging)] {
                        let fp = p(&wp, &[k]);
                        if let Some(r) = plan_reads(e, None) {
                            self.err(&fp, format!("workers `{}`: its `{k}` reads `{r}`; it reads only parameters and literals (V36)", w.name));
                            continue;
                        }
                        self.expr(e, &fp, scope, st, None);
                        self.int(e, &fp, scope);
                    }
                }
                let mut keys = BTreeSet::new();
                publishes(body, name, &mut keys);
                st.holds.clear();
                holds(body, &mut st.holds);
                st.fed = fed_names(body);
                st.timeline = Some((name.as_str(), keys));
                st.run_order = !order.is_plan();
                // an eviction body sees what the timeline sees where it stands, and `victim`
                for (b, bp) in on_evict {
                    let mut inner = scope.child().forked();
                    st.in_on_evict = true;
                    st.op_body = Some(("an `on_evict` body", "V35"));
                    let outer = st.fork_opens.replace(Vec::new());
                    self.body(b, &bp, &mut inner, st);
                    st.fork_opens = outer;
                    st.op_body = None;
                    st.in_on_evict = false;
                }
                // V24: a lane shares the descriptors the actor opened before the timeline (2026-12-30)
                let outer = st.fork_opens.replace(Vec::new());
                self.body(body, &p(pp, &["body"]), &scope.child().forked(), st);
                st.fork_opens = outer;
                st.timeline = None;
                st.run_order = false;
                st.fed.clear();
                st.caches.clear();
                st.resources.clear();
                st.holds.clear();
                st.workers.clear();
            }
            Node::Answered { index, from, count, workers, plan, bind, body } => {
                // the storage's answers for a range of keys (contract 0.34); as check.py's `n_answered`
                match &st.timeline {
                    None => self.err(pp, "answered: outside a timeline, where nothing is planned (V39)"),
                    Some((t, _)) => {
                        let t = *t;
                        if !st.run_order {
                            self.err(pp, format!("answered: in timeline `{t}`, whose order is the plan's: no run answers it (V39)"));
                        }
                        if !st.workers.contains(workers.as_str()) {
                            self.err(pp, format!("answered: timeline `{t}` declares no workers `{workers}` (V39)"));
                        }
                        if st.span.is_none() {
                            self.err(pp, "answered: outside a measured group, which is what waits for its bodies (V39)");
                        }
                    }
                }
                if let Some(plan) = plan.as_ref().filter(|x| !scope.sets.contains(x.as_str())) {
                    self.err(&p(pp, &["plan"]), format!("answered: `plan` `{plan}` is no array a `holds`, a `set`, or an `answered` bound before it (V39)"));
                }
                if !is_ident(index) {
                    self.err(&p(pp, &["index"]), "not an identifier");
                }
                for (k, e) in [("from", from.as_ref()), ("count", Some(count))] {
                    if let Some(e) = e {
                        self.expr(e, &p(pp, &[k]), scope, st, None);
                        self.int(e, &p(pp, &[k]), scope);
                    }
                }
                if expects(body).is_empty() {
                    self.err(pp, "answered: its body declares no answering op, one with `expect` (V39)");
                }
                let bp = p(pp, &["body"]);
                let mut bans = Vec::new();
                evict_bans(body, &bp, &mut bans);
                for (bp2, what) in bans {
                    self.err(&bp2, format!("a `{what}` in an `answered` body, which only issues its ops on a worker lane (V39)"));
                }
                let outer = st.span.take();
                st.op_body = Some(("an `answered` body", "V39"));
                let nonneg = from.as_ref().map_or(true, |e| self.at_least(e, 0, scope));
                let inner = scope.with_index(index, nonneg, None);
                self.body(body, &bp, &inner, st);
                st.op_body = None;
                st.span = outer;
                self.set_bind("answered", bind, pp, scope);
            }
            Node::Keep {} => {
                if !st.in_on_evict {
                    self.err(pp, "keep: outside a cache's `on_evict` body, where there is no victim to keep (V39)");
                }
            }
            Node::Answer { op, on, plan, then, otherwise } => {
                // an op that branches on its answer (contract 0.34); as check.py's `n_answer`
                match &st.timeline {
                    None => self.err(pp, "answer: outside a timeline, where nothing is planned (V39)"),
                    Some((t, _)) if !st.run_order => {
                        let t = *t;
                        self.err(pp, format!("answer: in timeline `{t}`, whose order is the plan's: no run answers it (V39)"));
                    }
                    _ => {}
                }
                let opp = p(pp, &["op"]);
                if op.is_control() {
                    self.err(&opp, format!("answer: `op` is a `{}`, not one op (V39)", op.kind()));
                } else {
                    if matches!(&**op, Node::Read { repeat: Some(_), .. } | Node::Write { repeat: Some(_), .. }) {
                        self.err(&opp, format!("answer: `op` is a `{}` of many ops, not one (V39)", op.kind()));
                    }
                    let expected = op.expect().unwrap_or_default();
                    if on.errno.is_empty() {
                        self.err(&p(pp, &["match"]), "answer: `match` names no error (V39)");
                    }
                    for e in &on.errno {
                        if !expected.contains(e) {
                            self.err(&p(pp, &["match"]), format!("answer: `match` names {e}, which its `op` does not expect (V39)"));
                        }
                    }
                    self.body(std::slice::from_ref(&**op), &opp, scope, st);
                }
                self.expr(plan, &p(pp, &["plan"]), scope, st, None);
                self.typed(plan, &p(pp, &["plan"]), scope, "a condition", NOT_CONDITION);
                for (k, b) in [("then", then), ("else", otherwise)] {
                    let bp = p(pp, &[k]);
                    let mut bans = Vec::new();
                    evict_bans(b, &bp, &mut bans);
                    for (bp2, what) in bans {
                        self.err(&bp2, format!("a `{what}` in an `answer`'s `{k}`, which only issues ops (V39)"));
                    }
                    self.body(b, &bp, scope, st);
                }
            }
            Node::Holds { cache, index, keys, bind } => {
                // every index of a key range a cache holds (contract 0.28); as check.py's `n_holds`
                self.keys_stmt("holds", cache, keys, pp, scope, st);
                self.member_index(index, pp, scope, st);
                self.set_bind("holds", bind, pp, scope);
            }
            Node::Set { bind, op, of } => {
                // arrays a `holds` or a `set` bound, combined (contract 0.28); as check.py's `n_set`
                if !["union", "intersect", "minus"].contains(&op.as_str()) {
                    self.err(pp, format!("set: `op` `{op}` is not `union`, `intersect`, or `minus` (V33)"));
                }
                if of.len() < 2 {
                    self.err(pp, format!("set: `of` names {} array; an operation is over two or more (V33)", of.len()));
                }
                let mut said: Vec<&str> = Vec::new();
                for a in of {
                    if !scope.sets.contains(a.as_str()) && !said.contains(&a.as_str()) {
                        said.push(a);
                        self.err(pp, format!("set: `{a}` is no array a `holds` or a `set` bound before it (V33)"));
                    }
                }
                self.set_bind("set", bind, pp, scope);
            }
            Node::Touch { cache, index, keys } => {
                self.keys_stmt("touch", cache, keys, pp, scope, st);
                self.member_index(index, pp, scope, st);
            }
            Node::Store { cache, index, keys, size, present, hold, found, taken } => {
                self.member_index(index, pp, scope, st);
                if let Some(a) = taken {
                    if !is_ident(a) {
                        self.err(&p(pp, &["taken"]), "not an identifier");
                    }
                    if self.ast.params.contains_key(a) {
                        self.err(&p(pp, &["taken"]), format!("store: `taken` `{a}` has the name of a parameter, which `elem` and `len` also read (V32)"));
                    }
                }
                if let Some((unit, full)) = self.keys_stmt("store", cache, keys, pp, scope, st) {
                    match (unit, size) {
                        (CacheUnit::Bytes, None) => self.err(pp, format!("store: cache `{cache}` counts bytes, so the store needs a `size` (V33)")),
                        (CacheUnit::Entries, Some(_)) => self.err(pp, format!("store: cache `{cache}` counts entries, so the store takes no `size` (V33)")),
                        _ => {}
                    }
                    if full == Full::Wait && *present != Present::Touch {
                        self.err(pp, format!("store: cache `{cache}` waits when full, which only a store of `present: touch` decides before it changes anything (V33)"));
                    }
                }
                if let Some(h) = hold {
                    if !is_ident(h) {
                        self.err(&p(pp, &["hold"]), "not an identifier");
                    }
                    if *present != Present::Touch {
                        self.err(pp, format!("store: `hold` `{h}` holds what a store of `present: touch` touches and stores, and this one is not (V34)"));
                    }
                }
                if let Some(e) = size {
                    self.expr(e, &p(pp, &["size"]), scope, st, None);
                    self.int(e, &p(pp, &["size"]), scope);
                }
                if let Some(b) = found {
                    if !is_ident(b) {
                        self.err(&p(pp, &["found"]), "not an identifier");
                    }
                    scope.bind(b, &LOOKUP_DEF, true, Some("int"), (None, None));
                    scope.unpositional.insert(b.as_str(), "V33");
                }
                if let Some(a) = taken {
                    scope.arrays.insert(a.as_str());
                    scope.taken.insert(a.as_str());
                }
            }
            Node::Acquire { resource, index, n, hold } => {
                self.member_index(index, pp, scope, st);
                if !is_ident(hold) {
                    self.err(&p(pp, &["hold"]), "not an identifier");
                }
                if st.timeline.is_none() {
                    self.err(pp, "acquire: outside a timeline, where nothing is planned (V34)");
                } else if !st.resources.contains(resource.as_str()) {
                    self.err(pp, format!("acquire: no timeline declares resource `{resource}` around it (V34)"));
                }
                self.expr(n, &p(pp, &["n"]), scope, st, None);
                self.int(n, &p(pp, &["n"]), scope);
            }
            Node::Release { hold } => match &st.timeline {
                None => self.err(pp, "release: outside a timeline, where nothing is planned (V34)"),
                Some((t, _)) => {
                    if !st.holds.contains(hold.as_str()) {
                        let t = *t;
                        self.err(pp, format!("release: no `acquire` or `store` of timeline `{t}` holds `{hold}` (V34)"));
                    }
                }
            },
            Node::Publish { timeline, group, values } => {
                self.in_timeline(timeline, "publish", pp, st);
                if let Some(g) = group {
                    self.expr(g, &p(pp, &["group"]), scope, st, None);
                    self.int(g, &p(pp, &["group"]), scope);
                }
                for (k, e) in values {
                    let vp = p(pp, &["values", k]);
                    if !is_ident(k) {
                        self.err(&vp, "not an identifier");
                    }
                    self.expr(e, &vp, scope, st, None);
                }
            }
            Node::Count { name, n } => {
                // contract 0.39: a count of what the run did, a timeline's alone (its judged
                // window by the lane's demand clock)
                if !is_ident(name) {
                    self.err(&p(pp, &["name"]), "not an identifier");
                }
                if st.timeline.is_none() {
                    self.err(pp, format!("count `{name}` outside a timeline: a count is a timeline's, judged by its lanes' demand clock (V44)"));
                }
                self.expr(n, &p(pp, &["n"]), scope, st, None);
                self.int(n, &p(pp, &["n"]), scope);
            }
            Node::Demand { values } => {
                if st.timeline.is_none() {
                    self.err(pp, "demand: outside a timeline, where no order follows the run (V37)");
                }
                if let Some(what) = &st.fed_by {
                    self.err(pp, format!("under a condition, bound, or width that reads {what}, which follows the run: a `demand` is the same for every system under test (V37)"));
                }
                if values.is_empty() {
                    self.err(pp, "demand: no values (V37)");
                }
                for (k, e) in values {
                    let vp = p(pp, &["values", k]);
                    if !is_ident(k) {
                        self.err(&vp, "not an identifier");
                    }
                    self.expr(e, &vp, scope, st, None);
                    self.int(e, &vp, scope);
                    if let Some(what) = fed_read(e, &st.fed) {
                        self.err(&vp, format!("reads {what}, which follows the run: a `demand` is the same for every system under test (V37)"));
                    }
                }
            }
            Node::Array { name, count, index, value } => {
                if !is_ident(name) {
                    self.err(&p(pp, &["name"]), "not an identifier");
                }
                if !is_ident(index) {
                    self.err(&p(pp, &["index"]), "not an identifier");
                }
                if st.loops > 0 {
                    self.err(pp, format!("array `{name}` inside a loop: its values are computed once, where it stands, and a loop would compute them again each iteration (V32)"));
                }
                if self.ast.params.contains_key(name) {
                    self.err(&p(pp, &["name"]), format!("array `{name}` has the name of a parameter, which `elem` and `len` also read (V32)"));
                }
                self.expr(count, &p(pp, &["count"]), scope, st, None);
                self.int(count, &p(pp, &["count"]), scope);
                self.at_most(count, &p(pp, &["count"]), MAX_ITEMS, |n| array_past(name, n));
                let inner = scope.with_index(index, true, None);
                self.expr(value, &p(pp, &["value"]), &inner, st, None);
                scope.arrays.insert(name.as_str());
            }
            _ => self.op(node, pp, scope, st),
        }
    }

    /// V30: a `publish`, `published`, or `entry` names the timeline it is in.
    /// V35, V36 (contract 0.22): `published` and `entry` read the timeline's log, which a body
    /// that only issues ops does not: its lane steps after the lane that evicted or submitted,
    /// so what it would read is the planner's order, not the abstract's.
    fn reads_state(&mut self, what: &str, path: &P, st: &ActorState<'a>) {
        if let Some((body, rule)) = st.op_body {
            self.err(path, format!("{what}: in {body}, which reads no state of its timeline ({rule})"));
        }
    }

    fn in_timeline(&mut self, name: &str, what: &str, path: &P, st: &ActorState<'a>) -> bool {
        match &st.timeline {
            Some((t, _)) if *t == name => true,
            _ => {
                self.err(path, format!("{what}: no timeline `{name}` encloses it (V30)"));
                false
            }
        }
    }

    fn op(&mut self, node: &'a Node, pp: &P, scope: &mut Scope<'a>, st: &mut ActorState<'a>) {
        let kind = node.kind();
        // handles
        let mut handles: Vec<(&str, &'a Handle)> = Vec::new();
        let mut exprs: Vec<(&str, &'a Expr)> = Vec::new();
        let mut expect: Option<&'a Expect> = None;
        match node {
            Node::Open { file, flags, mode, expect: ex } => {
                handles.push(("file", file));
                expect = Some(ex);
                if flags.is_empty() {
                    self.err(&p(pp, &["flags"]), "at least one flag");
                }
                let mut seen = HashSet::new();
                for f in flags {
                    if !seen.insert(f) {
                        self.err(&p(pp, &["flags"]), format!("duplicate flag {f:?}"));
                    }
                }
                if let Some(m) = mode {
                    if *m > 4095 {
                        self.err(&p(pp, &["mode"]), "mode > 0o7777");
                    }
                }
            }
            Node::Close(f) | Node::Fstat(f) | Node::Stat(f) | Node::Fsync(f) | Node::Fdatasync(f) | Node::Unlink(f) => {
                handles.push(("file", &f.file));
                expect = Some(&f.expect);
            }
            Node::Access { file, mode, expect: ex } => {
                handles.push(("file", file));
                expect = Some(ex);
                // V50: a mode access(2) takes, F_OK alone or some of the permissions, each once
                use crate::ast::AccessMode;
                if mode.is_empty() {
                    self.err(&p(pp, &["mode"]), "an empty mode: F_OK, or some of R_OK, W_OK, X_OK (V50)");
                } else if mode.contains(&AccessMode::Exists) && mode.len() > 1 {
                    self.err(&p(pp, &["mode"]), "F_OK with a permission: F_OK stands alone (V50)");
                }
                for (i, m) in mode.iter().enumerate() {
                    if mode[..i].contains(m) {
                        self.err(&p(pp, &["mode"]), format!("duplicate mode {} (V50)", m.name()));
                    }
                }
            }
            Node::Read { file, len, offset, repeat, expect: ex } => {
                handles.push(("file", file));
                exprs.push(("len", len));
                if let Some(e) = offset {
                    exprs.push(("offset", e));
                }
                if let Some(Repeat::Count(e)) = repeat {
                    exprs.push(("repeat", e));
                }
                expect = Some(ex);
            }
            Node::Write { file, len, offset, repeat, expect: ex } => {
                handles.push(("file", file));
                exprs.push(("len", len));
                if let Some(e) = offset {
                    exprs.push(("offset", e));
                }
                if let Some(e) = repeat {
                    exprs.push(("repeat", e));
                }
                expect = Some(ex);
            }
            Node::Lseek { file, offset, .. } => {
                handles.push(("file", file));
                exprs.push(("offset", offset));
            }
            Node::Ioctl { file, expect: ex, .. } => {
                handles.push(("file", file));
                expect = Some(ex);
            }
            Node::Fadvise { file, offset, len, expect: ex, .. } => {
                handles.push(("file", file));
                if let Some(e) = offset {
                    exprs.push(("offset", e));
                }
                if let Some(e) = len {
                    exprs.push(("len", e));
                }
                expect = Some(ex);
            }
            Node::Ftruncate { file, len, expect: ex } | Node::Truncate { file, len, expect: ex } => {
                handles.push(("file", file));
                exprs.push(("len", len));
                expect = Some(ex);
            }
            Node::Fallocate { file, offset, len, mode, expect: ex } => {
                handles.push(("file", file));
                if let Some(e) = offset {
                    exprs.push(("offset", e));
                }
                exprs.push(("len", len));
                expect = Some(ex);
                // V29: a mode `fallocate(2)` takes, never one the kernel would refuse at the run
                for (i, f) in mode.iter().enumerate() {
                    if mode[..i].contains(f) {
                        self.err(&p(pp, &["mode"]), format!("duplicate flag {}", f.name()));
                    }
                }
                if let Some(why) = crate::ast::FallocFlag::refused(mode) {
                    self.err(&p(pp, &["mode"]), format!("{why} (V29)"));
                }
            }
            Node::Mkdir { dir, mode, expect: ex } => {
                handles.push(("dir", dir));
                expect = Some(ex);
                if let Some(m) = mode {
                    if *m > 4095 {
                        self.err(&p(pp, &["mode"]), "mode > 0o7777");
                    }
                }
            }
            Node::Rmdir { dir, expect: ex } | Node::Readdir { dir, expect: ex, .. } => {
                handles.push(("dir", dir));
                expect = Some(ex);
            }
            Node::Rename { from, to, expect: ex } => {
                handles.push(("from", from));
                handles.push(("to", to));
                expect = Some(ex);
            }
            _ => unreachable!("control node in op()"),
        }
        if let Some(Some(list)) = expect {
            if list.is_empty() {
                self.err(&p(pp, &["expect"]), "empty expect list");
            }
            let mut seen = HashSet::new();
            for e in list {
                if !is_errno(e) {
                    self.err(&p(pp, &["expect"]), format!("`{e}` is not an errno name"));
                }
                if !seen.insert(e) {
                    self.err(&p(pp, &["expect"]), format!("duplicate errno `{e}`"));
                }
            }
        }
        for (key, h) in &handles {
            self.handle(h, &p(pp, &[key]), scope, st);
        }
        for (key, e) in &exprs {
            self.expr(e, &p(pp, &[key]), scope, st, None);
            self.int(e, &p(pp, &[key]), scope);
        }
        if let Node::Write { file, .. } = node {
            self.note_write(file, scope, st);
        }
        // V24: a sub-actor shares the descriptors it inherits, and with them the kernel's file
        // position, so an op at that position on one is timing-dependent
        if let Some(opened) = &mut st.fork_opens {
            let unpositioned = match node {
                Node::Open { file, .. } => {
                    opened.push(format!("{file:?}"));
                    None
                }
                Node::Read { file, offset: None, .. } => Some(("read", file)),
                Node::Write { file, offset: None, .. } => Some(("write", file)),
                Node::Lseek { file, .. } => Some(("lseek", file)),
                Node::Readdir { dir, .. } => Some(("readdir", dir)),
                _ => None,
            };
            if let Some((what, _)) = unpositioned.filter(|(_, h)| !opened.contains(&format!("{h:?}"))) {
                if what == "readdir" {
                    self.err(&p(pp, &["dir"]), "readdir of a handle this `parallel`, `loader`, or `timeline` body did not open: its sub-actors or lanes share the descriptor and its position, so which of them listed the entries would depend on timing; open the directory in the body (V24)");
                } else {
                    self.err(&p(pp, &["file"]), format!("{what} that uses the file position of a handle this `parallel`, `loader`, or `timeline` body did not open: its sub-actors or lanes share the descriptor and its position, so the offsets would depend on timing; give an `offset`, or open the handle in the body (V24)"));
                }
            }
        }
        if let Node::Read { file, repeat: Some(Repeat::UntilEof(_)), .. } = node {
            self.check_until_eof(file, pp, scope, st);
        }
        // V12: datasets are read-only
        if matches!(node, Node::Write { .. } | Node::Truncate { .. } | Node::Ftruncate { .. } | Node::Fallocate { .. } | Node::Unlink(_) | Node::Rename { .. } | Node::Mkdir { .. } | Node::Rmdir { .. }) {
            for (key, h) in &handles {
                if let Some(ds) = self.dataset_of(h, scope) {
                    self.err(&p(pp, &[key]), format!("{kind} on dataset `{ds}`: datasets are read-only (V12)"));
                }
            }
        }
        if let Node::Open { file, flags, .. } = node {
            if flags.contains(&OpenFlag::DIRECT) {
                // an open's own O_DIRECT, which a mapping cannot carry out (S-24), as `cache:
                // direct` is refused under `mmap`
                if self.ast.posix.as_deref() == Some("mmap") {
                    self.err(&p(pp, &["flags"]), "open with DIRECT under `mmap`: its reads are page faults on a mapping, through the page cache");
                }
                self.direct.push(self.shown(pp));
            }
            let writes = flags.iter().any(|f| matches!(f, OpenFlag::WRONLY | OpenFlag::RDWR | OpenFlag::CREAT | OpenFlag::TRUNC | OpenFlag::APPEND));
            if writes {
                if let Some(ds) = self.dataset_of(file, scope) {
                    self.err(&p(pp, &["flags"]), format!("open for writing on dataset `{ds}`: datasets are read-only (V12)"));
                }
                if let Some(ns) = self.input_namespace_of(file, scope) {
                    self.err(&p(pp, &["flags"]), format!("open for writing on input namespace `{ns}`: input namespaces are read-only (V14)"));
                }
            }
        }
        // V14: input namespaces are read-only
        if matches!(node, Node::Write { .. } | Node::Truncate { .. } | Node::Ftruncate { .. } | Node::Fallocate { .. } | Node::Unlink(_) | Node::Rename { .. } | Node::Mkdir { .. } | Node::Rmdir { .. }) {
            for (key, h) in &handles {
                if let Some(ns) = self.input_namespace_of(h, scope) {
                    self.err(&p(pp, &[key]), format!("{kind} on input namespace `{ns}`: input namespaces are read-only (V14)"));
                }
            }
        }
        // V18: an object of a namespace in an object store is written once, in order, by one
        // upload; the forms that would rewrite, extend, or read it in place have no object form
        let v18 = match node {
            Node::Open { file, flags, .. } => flags
                .iter()
                .find(|f| matches!(f, OpenFlag::APPEND | OpenFlag::RDWR | OpenFlag::EXCL))
                .map(|f| (file, format!("open with {f:?}"), "flags"))
                // an upload is begun by WRONLY alone: CREAT or TRUNC on a read-only handle
                // would make or empty an object the handle never writes
                .or_else(|| match flags.contains(&OpenFlag::WRONLY) {
                    true => None,
                    false => flags.iter().find(|f| matches!(f, OpenFlag::CREAT | OpenFlag::TRUNC)).map(|f| (file, format!("open with {f:?} without WRONLY"), "flags")),
                }),
            Node::Ftruncate { file, .. } => Some((file, "ftruncate".to_string(), "file")),
            Node::Truncate { file, .. } => Some((file, "truncate".to_string(), "file")),
            Node::Fallocate { file, .. } => Some((file, "fallocate".to_string(), "file")),
            _ => None,
        };
        if let Some((h, what, key)) = v18 {
            if let Some(ns) = self.object_store_namespace(h, scope) {
                let why = match what.ends_with("without WRONLY") {
                    true => "an object is made only by the upload an open with WRONLY begins, and a read-only handle writes none".to_string(),
                    false => format!("an object is written once, in order from 0, and has no {what}"),
                };
                self.err(&p(pp, &[key]), format!("{what} on namespace `{ns}`, declared `protocol: s3`: {why} (V18)"));
            }
        }
    }

    /// Namespace name if the handle is (a binding to) an object of a namespace declared
    /// `protocol: s3`.
    fn object_store_namespace(&self, h: &'a Handle, scope: &Scope<'a>) -> Option<&'a str> {
        let ns = self.object_namespace(h, scope)?;
        if self.ast.namespaces.get(ns).and_then(|n| n.protocol) == Some(Protocol::S3) { Some(ns) } else { None }
    }

    /// Namespace name if the handle is (a binding that may be) an object of an `input` namespace.
    fn input_namespace_of(&self, h: &'a Handle, scope: &Scope<'a>) -> Option<&'a str> {
        if let Handle::Ref(name) = h {
            return scope.reads_of(name).1;
        }
        let ns = self.object_namespace(h, scope)?;
        if self.ast.namespaces.get(ns).and_then(|n| n.input).unwrap_or(false) { Some(ns) } else { None }
    }

    /// Dataset name if the handle is (a binding that may be) a dataset file, dir, sample, region,
    /// or chunk.
    fn dataset_of(&self, h: &'a Handle, scope: &Scope<'a>) -> Option<&'a str> {
        match h {
            Handle::Ref(name) => scope.reads_of(name).0,
            Handle::File(f) => match (&f.dataset, &f.of) {
                (Some(ds), _) => Some(ds.as_str()),
                (None, Some(of)) => self.dataset_of(of, scope),
                _ => None,
            },
            Handle::Dir { dataset, .. } => Some(dataset.as_str()),
            Handle::Consume(ds) | Handle::Inventory(ds) => Some(ds.as_str()),
            Handle::Pick(pk) => Some(pk.dataset.as_str()),
            Handle::Unit(u) => self.dataset_of(&u.of, scope),
            Handle::Column(c) => self.dataset_of(&c.of, scope),
            Handle::Object { .. } => None,
        }
    }

    /// V12, V14: the dataset and the `input` namespace a `let` value may name, so a write
    /// through the binding is refused if any handle it may hold is read-only: a handle, an
    /// alias or an `at` of a binding by what that binding may name, a `cond` by either arm, the
    /// `then` arm's first (RC1 review: a handle chosen by `cond` from a dataset handle was
    /// written through unrefused). As `check.py`'s `may_name`.
    fn may_name(&self, v: &'a ExprLike, scope: &Scope<'a>) -> ReadOnly<'a> {
        match v {
            ExprLike::Handle(h) => (self.dataset_of(h, scope), self.input_namespace_of(h, scope)),
            ExprLike::Expr(Expr::Node(n)) => match n.as_ref() {
                ExprNode::Ref(name) => scope.reads_of(name),
                ExprNode::At { name, .. } if !scope.forward.contains(name.as_str()) => scope.reads_of(name),
                ExprNode::Cond(c) => {
                    let (t, e) = (self.may_name(&c.then, scope), self.may_name(&c.otherwise, scope));
                    (t.0.or(e.0), t.1.or(e.1))
                }
                ExprNode::Table(t) => t.arms().fold((None, None), |acc, v| {
                    let m = self.may_name(v, scope);
                    (acc.0.or(m.0), acc.1.or(m.1))
                }),
                _ => (None, None),
            },
            _ => (None, None),
        }
    }

    /// V51: what a value may hold that has no path of its own to test: a handle, a binding by
    /// what it is bound to (RC2: a directory passed through a `let`), a `cond` or a `table` by any
    /// arm. `seen` ends a binding made of itself.
    fn nameless(&self, v: &'a ExprLike, scope: &Scope<'a>, seen: &mut HashSet<&'a str>) -> Option<&'static str> {
        match v {
            ExprLike::Handle(h) => self.nameless_handle(h, scope, seen),
            ExprLike::Expr(Expr::Node(n)) => match n.as_ref() {
                ExprNode::Ref(name) | ExprNode::At { name, .. } => self.nameless_binding(name, scope, seen),
                ExprNode::Cond(c) => self.nameless(&c.then, scope, seen).or_else(|| self.nameless(&c.otherwise, scope, seen)),
                ExprNode::Table(t) => t.arms().find_map(|v| self.nameless(v, scope, seen)),
                _ => None,
            },
            _ => None,
        }
    }

    fn nameless_binding(&self, name: &'a str, scope: &Scope<'a>, seen: &mut HashSet<&'a str>) -> Option<&'static str> {
        if !seen.insert(name) {
            return None;
        }
        self.nameless(scope.lookup(name)?, scope, seen)
    }

    fn nameless_handle(&self, h: &'a Handle, scope: &Scope<'a>, seen: &mut HashSet<&'a str>) -> Option<&'static str> {
        match h {
            Handle::Ref(name) => self.nameless_binding(name, scope, seen),
            Handle::Dir { .. } => Some("a directory of a dataset"),
            Handle::Inventory(_) => Some("an inventory"),
            Handle::Unit(_) => Some("a unit"),
            Handle::Column(_) => Some("a column"),
            _ => None,
        }
    }

    fn object_namespace(&self, h: &'a Handle, scope: &Scope<'a>) -> Option<&'a str> {
        match h {
            Handle::Ref(name) => match scope.lookup(name) {
                Some(ExprLike::Handle(v)) => self.object_namespace(v, scope),
                _ => None,
            },
            Handle::Object { namespace, .. } => Some(namespace.as_str()),
            _ => None,
        }
    }

    fn note_write(&mut self, h: &'a Handle, scope: &Scope<'a>, st: &mut ActorState<'a>) {
        if let Handle::Ref(name) = h {
            if self.object_namespace(h, scope).is_some() {
                st.written.insert(name.as_str());
            }
        }
    }

    fn check_until_eof(&mut self, h: &'a Handle, pp: &P, scope: &Scope<'a>, st: &ActorState<'a>) {
        if let Some(ns) = self.object_namespace(h, scope) {
            if matches!(self.ast.namespaces.get(ns).map(|n| &n.size), Some(NsSize::AsWritten(_))) {
                let ok = matches!(h, Handle::Ref(name) if st.written.contains(name.as_str()));
                if !ok {
                    self.err(pp, "until_eof on an as_written object needs the handle binding the creating writes used (same position)");
                }
            }
        }
    }

    // ---- V27: the kind a value is known to have ----

    /// The value in effect of parameter `name`: given, else the default.
    fn param_value(&self, name: &str) -> Option<&PValue> {
        self.given.and_then(|g| g.get(name)).or_else(|| self.ast.params.get(name).and_then(|p| p.default.as_ref()))
    }

    /// V1: a parameter whose value in effect names, through `param`s, the parameter itself is
    /// defined by nothing (and the rules that follow a `param` to its value, V3, V25, would
    /// never return). Each parameter on a cycle is refused with the shortest one, its names
    /// in sorted order at each step. True when there is one. As `check.py`'s `param_cycles`.
    fn param_cycles(&mut self) -> bool {
        let ast = self.ast;
        let refs = |name: &str| -> BTreeSet<&str> {
            let mut out = BTreeSet::new();
            if let Some(v) = self.param_value(name) {
                pvalue_refs(v, &mut out);
            }
            out.retain(|n| ast.params.contains_key(*n));
            out
        };
        let mut found = Vec::new();
        for start in ast.params.keys() {
            let mut prev: HashMap<&str, &str> = HashMap::new();
            let mut queue: std::collections::VecDeque<&str> = std::collections::VecDeque::new();
            for n in refs(start) {
                prev.entry(n).or_insert(start.as_str());
                queue.push_back(n);
            }
            while let Some(n) = queue.pop_front() {
                if n == start {
                    let mut chain = vec![start.as_str()];
                    let mut cur = prev[start.as_str()];
                    while cur != start {
                        chain.push(cur);
                        cur = prev[cur];
                    }
                    chain.push(start);
                    chain.reverse();
                    found.push((start.clone(), chain.join(" -> ")));
                    break;
                }
                for m in refs(n) {
                    if !prev.contains_key(m) {
                        prev.insert(m, n);
                        queue.push_back(m);
                    }
                }
            }
        }
        for (name, chain) in &found {
            self.err(&vec!["params".into(), name.clone()], format!("parameter `{name}` is defined through itself ({chain}) (V1)"));
        }
        !found.is_empty()
    }

    /// V27: the kind a value is known to have where the document shows it: a literal, a
    /// parameter by its value in effect, an element of a parameter array whose elements are of
    /// one kind, a binding by its value, an expression whose result is an integer or a bool
    /// whatever its operands, a `cond` whose arms are of one kind. `None` when it is not known
    /// before the run. As `check.py`'s `kind`.
    fn kind(&self, e: &Expr, scope: &Scope<'a>) -> Option<&'static str> {
        let node = match e {
            Expr::Lit(l) => return Some(literal_kind(l)),
            Expr::Node(n) => n.as_ref(),
        };
        match node {
            ExprNode::Ref(name) | ExprNode::Index(name) if scope.fields.contains(name.as_str()) => None,
            ExprNode::Ref(name) => scope.kind_of(name),
            ExprNode::At { name, .. } => if scope.forward.contains(name.as_str()) { None } else { scope.kind_of(name) },
            // a required parameter (contract 0.11) with no value yet: its declared kind
            ExprNode::Param(name) => self.param_value(name).map(pvalue_kind).or_else(|| self.ast.params.get(name).map(|p| p.kind.name()))
                .or_else(|| RESERVED.contains(&name.as_str()).then_some("int")),
            ExprNode::Elem { array, .. } => match self.param_value(array) {
                Some(PValue::Array(a)) if !a.is_empty() => {
                    let known = self.elem_kinds.borrow().get(array.as_str()).copied();
                    known.unwrap_or_else(|| {
                        #[cfg(test)]
                        tests::SCANNED.with(|c| c.set(c.get() + a.len()));
                        let k = pvalue_kind(&a[0]);
                        let one = a.iter().all(|x| pvalue_kind(x) == k).then_some(k);
                        self.elem_kinds.borrow_mut().insert(array.clone(), one);
                        one
                    })
                }
                None => self.ast.params.get(array).and_then(|p| p.items).map(Kind::name),
                _ => None,
            },
            ExprNode::Index(_) | ExprNode::Actor(_) | ExprNode::Count(_) | ExprNode::Dirs(_) | ExprNode::Len(_) | ExprNode::Run { .. } | ExprNode::Below { .. } | ExprNode::Published(_) | ExprNode::Size(_)
            | ExprNode::Offset(_) | ExprNode::UnitIndex(_) | ExprNode::Units(_) | ExprNode::Chunks(_) | ExprNode::Now(_) | ExprNode::DemandNow(_) | ExprNode::Cached(_) | ExprNode::Used(_) | ExprNode::Entries(_) | ExprNode::Victim(_) | ExprNode::Member(_) => Some("int"),
            ExprNode::Eq(_) | ExprNode::Ne(_) | ExprNode::Lt(_) | ExprNode::Le(_) | ExprNode::Gt(_) | ExprNode::Ge(_) | ExprNode::And(_)
            | ExprNode::Or(_) | ExprNode::Not(_) => Some("bool"),
            ExprNode::Cond(c) => {
                let t = self.like_kind(&c.then, scope);
                if t == self.like_kind(&c.otherwise, scope) { t } else { None }
            }
            // a table's place without values; else the one kind of its arms
            ExprNode::Table(t) if t.values.is_none() => Some("int"),
            ExprNode::Table(t) => {
                let mut k = t.arms().map(|v| self.like_kind(v, scope));
                let first = k.next().flatten();
                if k.all(|x| x == first) { first } else { None }
            }
            ExprNode::NameMatches(_) => Some("bool"),
            ExprNode::Draw(d) => self.draw_kind(&d.dist, scope),
            ExprNode::Fresh(_) | ExprNode::Shared { .. } | ExprNode::Prefix(_) | ExprNode::Cat(_) => Some("seq"),
            ExprNode::SeqLen(_) | ExprNode::ChunkKey { .. } | ExprNode::Permute(_) => Some("int"),
            _ => None,
        }
    }

    /// V27: the kind a draw of `d` yields where the document shows it: a distribution what
    /// `draw_kind_dist` says; a parameter whose value is a distribution what that distribution
    /// yields; a `cond` whose arms yield one kind that kind; any other expression its own kind,
    /// drawn as a constant. `None` when it is not known before the run. As `check.py`'s
    /// `drawkind`.
    fn draw_kind(&self, d: &DistRef, scope: &Scope<'a>) -> Option<&'static str> {
        match d {
            DistRef::Dist(d) => self.draw_kind_dist(d, scope),
            DistRef::Expr(e) => self.draw_kind_expr(e, scope),
        }
    }

    fn draw_kind_expr(&self, e: &Expr, scope: &Scope<'a>) -> Option<&'static str> {
        if let Expr::Node(n) = e {
            match n.as_ref() {
                ExprNode::Param(name) => {
                    if let (true, Some(PValue::Dist(pd))) = (self.ast.params.contains_key(name), self.param_value(name)) {
                        // a parameter defined through itself is refused by V1 (after the
                        // parameters' values are walked, so this walk may meet one first)
                        if self.drawing.borrow().iter().any(|x| x == name) {
                            return None;
                        }
                        self.drawing.borrow_mut().push(name.clone());
                        // a parameter's distribution is judged where it is declared, no binding in scope
                        let k = self.draw_kind_dist(pd, &Scope::new(HashSet::new()));
                        self.drawing.borrow_mut().pop();
                        return k;
                    }
                }
                ExprNode::Cond(c) => {
                    let arm = |v: &ExprLike| match v {
                        ExprLike::Expr(e) => self.draw_kind_expr(e, scope),
                        ExprLike::Dist(d) => self.draw_kind_dist(d, scope),
                        ExprLike::Handle(_) => Some("handle"),
                    };
                    let t = arm(&c.then);
                    return if t == arm(&c.otherwise) { t } else { None };
                }
                ExprNode::Table(t) if t.values.is_some() => {
                    let arm = |v: &ExprLike| match v {
                        ExprLike::Expr(e) => self.draw_kind_expr(e, scope),
                        ExprLike::Dist(d) => self.draw_kind_dist(d, scope),
                        ExprLike::Handle(_) => Some("handle"),
                    };
                    let mut k = t.arms().map(arm);
                    let first = k.next().flatten();
                    return if k.all(|x| x == first) { first } else { None };
                }
                _ => {}
            }
        }
        match self.kind(e, scope) {
            Some("dist") => None,
            k => k,
        }
    }

    /// V27: the kind a draw of the distribution `d` yields: a `const` its argument's kind;
    /// `uniform`, `uniform64`, `normal`, `lognormal`, `zipf`, `hotset` an integer; an
    /// `empirical` whose values are of one kind that kind; a `mixture` whose arms yield one kind
    /// that kind (a `null` arm null).
    fn draw_kind_dist(&self, d: &Dist, scope: &Scope<'a>) -> Option<&'static str> {
        let mut kinds: Vec<Option<&'static str>> = match d {
            Dist::Const(e) => return self.kind(e, scope),
            Dist::Empirical { values, .. } => values.iter().map(|v| Some(literal_kind(v))).collect(),
            Dist::Mixture(arms) => arms.iter().map(|arm| match &arm.dist {
                None => Some("none"),
                Some(d) => self.draw_kind(d, scope),
            }).collect(),
            _ => return Some("int"),
        };
        kinds.sort();
        kinds.dedup();
        if kinds.len() == 1 { kinds[0] } else { None }
    }

    fn like_kind(&self, v: &ExprLike, scope: &Scope<'a>) -> Option<&'static str> {
        match v {
            ExprLike::Expr(e) => self.kind(e, scope),
            ExprLike::Dist(_) => Some("dist"),
            ExprLike::Handle(_) => Some("handle"),
        }
    }

    /// V27: a value the runner needs as `want` is not of a kind it refuses there.
    fn typed(&mut self, e: &Expr, path: &P, scope: &Scope<'a>, want: &str, refuse: &[&str]) {
        if let Some(k) = self.kind(e, scope) {
            if refuse.contains(&k) {
                self.err(path, format!("expected {want}, got {} (V27)", kind_name(k)));
            }
        }
    }

    /// V27: the runner compares two numbers, two strings, two bools, two handles, or `null`
    /// with anything (unequal unless both are); any other pair of kinds the document shows is
    /// refused, as the run would. As `check.py`'s `compared`.
    fn compared(&mut self, name: &str, a: &[Expr; 2], path: &P, scope: &Scope<'a>) {
        let (Some(x), Some(y)) = (self.kind(&a[0], scope), self.kind(&a[1], scope)) else { return };
        let number = |k: &str| k == "int" || k == "float";
        if x == "none" || y == "none" || (number(x) && number(y)) || (x == y && matches!(x, "str" | "bool" | "handle")) {
            return;
        }
        self.err(path, format!("{name}: cannot compare {} with {} (V27)", kind_name(x), kind_name(y)));
    }

    /// The parameter `elem`, `len`, or `sum` reads is declared (V1) and (V27) an array by its
    /// value in effect, and for `sum` (`numbers`) of integers and floats only, as the runner
    /// reads it.
    fn array(&mut self, name: &str, op: &str, path: &P, numbers: bool) {
        match self.param_value(name) {
            // a required parameter (contract 0.11) with no value yet: its declared kind
            None => match self.ast.params.get(name) {
                None => self.err(path, format!("unknown parameter array `{name}`")),
                Some(p) if p.kind != Kind::Array => self.err(path, format!("{op}: parameter `{name}` is not an array (V27)")),
                Some(p) => {
                    if let Some(k) = p.items.filter(|k| numbers && !matches!(k, Kind::Int | Kind::Float)) {
                        self.err(path, format!("{op}: an element of `{name}` is {} (V27)", kind_name(k.name())));
                    }
                }
            },
            Some(PValue::Array(a)) => {
                if numbers {
                    if let Some(k) = a.iter().map(pvalue_kind).find(|k| !matches!(*k, "int" | "float")) {
                        self.err(path, format!("{op}: an element of `{name}` is {} (V27)", kind_name(k)));
                    }
                }
            }
            Some(_) => self.err(path, format!("{op}: parameter `{name}` is not an array (V27)")),
        }
    }

    /// V33: an operand a `seq` is read from is one where the document shows its kind.
    /// V33 (contract 0.19): a `probe`, `touch`, or `store`: its cache and tier declared by the
    /// enclosing timeline, its `seq` a sequence, its integers integers; the tier's unit and
    /// `full`, when it is declared.
    #[allow(clippy::too_many_arguments)]
    /// V33 (contract 0.23): a `probe`, `touch`, or `store` names a cache of its timeline and a
    /// tier of it, and acts on a key range: `from` and `count` integers, `key` an integer
    /// read with the range's `index` in scope, as an `array`'s value is. The tier's unit and
    /// what it does when full, when the names are found.
    /// The array a `holds` or a `set` binds (contract 0.28): a name no parameter has, an array
    /// that varies with what the tiers hold, as a store's `taken`.
    fn set_bind(&mut self, what: &str, bind: &'a str, pp: &P, scope: &mut Scope<'a>) {
        let bp = p(pp, &["bind"]);
        if !is_ident(bind) {
            self.err(&bp, "not an identifier");
        }
        if self.ast.params.contains_key(bind) {
            self.err(&bp, format!("{what}: `bind` `{bind}` has the name of a parameter, which `elem` and `len` also read (V32)"));
        }
        scope.arrays.insert(bind);
        scope.taken.insert(bind);
        scope.sets.insert(bind);
    }

    /// A statement's member `index` (contract 0.31): an integer.
    fn member_index(&mut self, index: &'a Option<Expr>, pp: &P, scope: &Scope<'a>, st: &mut ActorState<'a>) {
        if let Some(e) = index {
            self.expr(e, &p(pp, &["index"]), scope, st, None);
            self.int(e, &p(pp, &["index"]), scope);
        }
    }

    fn keys_stmt(&mut self, what: &str, cache: &str, keys: &'a Keys, pp: &P, scope: &Scope<'a>, st: &mut ActorState<'a>) -> Option<(CacheUnit, Full)> {
        let found = st.caches.get(cache).copied();
        if found.is_none() {
            self.err(pp, format!("{what}: no timeline declares cache `{cache}` around it (V33)"));
        }
        let kp = p(pp, &["keys"]);
        if !is_ident(&keys.index) {
            self.err(&p(&kp, &["index"]), "not an identifier");
        }
        for (k, e) in [("from", keys.from.as_ref()), ("count", Some(&keys.count))] {
            if let Some(e) = e {
                self.expr(e, &p(&kp, &[k]), scope, st, None);
                self.int(e, &p(&kp, &[k]), scope);
            }
        }
        self.at_most(&keys.count, &p(&kp, &["count"]), MAX_ITEMS, |n| keys_past(what, n));
        let nonneg = keys.from.as_ref().map_or(true, |e| self.at_least(e, 0, scope));
        let inner = scope.with_index(&keys.index, nonneg, None);
        self.expr(&keys.key, &p(&kp, &["key"]), &inner, st, None);
        self.int(&keys.key, &p(&kp, &["key"]), &inner);
        found
    }

    fn seq_arg(&mut self, e: &Expr, what: &str, path: &P, scope: &Scope<'a>) {
        if let Some(k) = self.kind(e, scope) {
            if k != "seq" {
                self.err(path, format!("{what}: expected a seq, got {k} (V33)"));
            }
        }
    }

    fn int(&mut self, e: &Expr, path: &P, scope: &Scope<'a>) {
        self.typed(e, path, scope, "an integer", NOT_NUMBER);
    }

    /// A count the document shows to be past `most` is refused here, in the walk's words
    /// (2026-12-30, `schema/README.md` §1).
    fn at_most(&mut self, e: &Expr, path: &P, most: i64, say: impl Fn(i64) -> String) {
        if let Some(Number::Int(n)) = self.number_lit(e) {
            if n > most {
                self.err(path, say(n));
            }
        }
    }

    /// V27: a size or a pick's distribution is drawn (an expression that is not a distribution
    /// as a constant) and what it yields is read as an integer.
    fn drawn(&mut self, d: &DistRef, path: &P, scope: &Scope<'a>) {
        if let Some(k) = self.draw_kind(d, scope) {
            if NOT_NUMBER.contains(&k) {
                self.err(path, format!("expected an integer, got {} (V27)", kind_name(k)));
            }
        }
    }

    // ---- expressions ----

    /// V52: a `table`. As `check.py`'s `check_table`.
    fn table(&mut self, t: &'a crate::ast::Table, path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>, binding: Option<&'a str>) {
        self.expr(&t.at, &p(path, &["at"]), scope, st, None);
        self.int(&t.at, &p(path, &["at"]), scope);
        let Some((b, exact)) = t.bounds() else {
            self.err(path, "table: one of `from` and `keys` (V52)");
            return;
        };
        let what = if exact { "keys" } else { "from" };
        let bp = p(path, &[what]);
        let n = match b {
            Bounds::Array(name) => {
                if self.ast.params.contains_key(name.as_str()) {
                    self.array(name, "table", &bp, true);
                } else {
                    self.err(&bp, format!("table: `{name}` is no parameter array (V52)"));
                }
                // its length by the value in effect, as a list's (RC2)
                match self.param_value(name) {
                    Some(PValue::Array(a)) => Some(a.len()),
                    _ => None,
                }
            }
            Bounds::List(l) => {
                let mut lits = Vec::new();
                for (i, e) in l.iter().enumerate() {
                    let ep = p(&bp, &[&i.to_string()]);
                    match e {
                        Expr::Lit(Literal::Int(v)) => lits.push(*v),
                        Expr::Node(nd) if matches!(nd.as_ref(), ExprNode::Param(_)) => {
                            self.expr(e, &ep, scope, st, None);
                            self.int(e, &ep, scope);
                        }
                        _ => self.err(&ep, format!("table: each of `{what}` is an integer literal or a parameter (V52)")),
                    }
                }
                if lits.len() == l.len() {
                    if let Some(w) = lits.windows(2).find(|w| if exact { w[0] >= w[1] } else { w[0] > w[1] }) {
                        self.err(&bp, format!("table: `{what}` not in order, {} before {} (V52)", w[0], w[1]));
                    }
                }
                Some(l.len())
            }
        };
        if let (Some(v), Some(n)) = (&t.values, n) {
            if v.len() != n {
                let (one, unit) = if exact { ("key", "keys") } else { ("bound", "bounds") };
                self.err(&p(path, &["values"]), format!("table: `values` holds {} for {n} {unit}; a value a {one} (V52)", v.len()));
            }
        }
        let misses = exact || t.values.is_some();
        match (&t.otherwise, misses) {
            (None, true) => self.err(path, "table: `else` needed, the value of an `at` in no entry (V52)"),
            (Some(_), false) => self.err(&p(path, &["else"]), "table: a `from` without `values` never misses; no `else` (V52)"),
            _ => {}
        }
        for (i, v) in t.values.iter().flatten().enumerate() {
            self.exprlike(v, &p(path, &["values", &i.to_string()]), scope, st, binding);
        }
        if let Some(e) = &t.otherwise {
            self.exprlike(e, &p(path, &["else"]), scope, st, binding);
        }
        if t.values.is_some() {
            let kinds: BTreeSet<&str> = t.arms().filter_map(|v| self.like_kind(v, scope)).collect();
            if kinds.len() > 1 {
                self.err(path, "table: its values are not of one kind (V52)");
            }
        }
    }

    fn exprlike(&mut self, v: &'a ExprLike, path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>, binding: Option<&'a str>) {
        match v {
            ExprLike::Handle(h) => self.handle(h, path, scope, st),
            ExprLike::Dist(d) => self.dist(d, path, scope, st),
            ExprLike::Expr(e) => self.expr(e, path, scope, st, binding),
        }
    }

    fn dist(&mut self, d: &'a Dist, path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>) {
        match d {
            Dist::Empirical { values, weights } => {
                if values.is_empty() {
                    self.err(path, "empirical: no values");
                }
                if values.len() != weights.len() {
                    self.err(path, "empirical: values and weights differ in length");
                }
                if weights.iter().any(|w| !(*w >= 0.0)) {
                    self.err(path, "empirical: negative weight");
                }
            }
            Dist::Mixture(arms) => {
                if arms.is_empty() {
                    self.err(path, "mixture: no arms");
                }
                for (i, arm) in arms.iter().enumerate() {
                    if !(arm.weight >= 0.0) {
                        self.err(&p(path, &[&i.to_string(), "weight"]), "negative weight");
                    }
                    if let Some(d) = &arm.dist {
                        self.distref(d, &p(path, &[&i.to_string(), "dist"]), scope, st);
                    }
                }
            }
            Dist::Const(e) => self.expr(e, path, scope, st, None),
            Dist::Uniform { lo, hi } => {
                for (k, e) in [("lo", lo), ("hi", hi)] {
                    self.expr(e, &p(path, &[k]), scope, st, None);
                    self.int(e, &p(path, &[k]), scope);
                }
            }
            Dist::Uniform64 {} => {}
            Dist::Normal { mean, sd, min, max } => {
                for (k, e) in [("mean", Some(mean)), ("sd", Some(sd)), ("min", min.as_ref()), ("max", max.as_ref())] {
                    if let Some(e) = e {
                        self.expr(e, &p(path, &[k]), scope, st, None);
                        self.typed(e, &p(path, &[k]), scope, "a number", NOT_NUMBER);
                    }
                }
                self.bounds("normal", min.as_deref(), max.as_deref(), path);
            }
            Dist::Lognormal { median, sigma, min, max } => {
                if !(*sigma > 0.0) {
                    self.err(&p(path, &["sigma"]), "sigma must be > 0");
                }
                for (k, e) in [("median", Some(median)), ("min", min.as_ref()), ("max", max.as_ref())] {
                    if let Some(e) = e {
                        self.expr(e, &p(path, &[k]), scope, st, None);
                        self.typed(e, &p(path, &[k]), scope, "a number", NOT_NUMBER);
                    }
                }
                self.bounds("lognormal", min.as_deref(), max.as_deref(), path);
            }
            Dist::Zipf { s } => {
                if !(*s > 0.0) {
                    self.err(&p(path, &["s"]), "s must be > 0");
                }
            }
            Dist::Hotset { fraction, weight } => {
                if !(*fraction > 0.0 && *fraction <= 1.0) {
                    self.err(&p(path, &["fraction"]), "fraction must be in (0, 1]");
                }
                if !(*weight >= 0.0 && *weight <= 1.0) {
                    self.err(&p(path, &["weight"]), "weight must be in [0, 1]");
                }
            }
        }
    }

    fn distref(&mut self, d: &'a DistRef, path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>) {
        match d {
            DistRef::Dist(d) => self.dist(d, path, scope, st),
            DistRef::Expr(e) => self.expr(e, path, scope, st, None),
        }
    }

    fn expr(&mut self, e: &'a Expr, path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>, binding: Option<&'a str>) {
        let node = match e {
            Expr::Lit(_) => return,
            Expr::Node(n) => n.as_ref(),
        };
        match node {
            ExprNode::Param(name) => {
                if !self.ast.params.contains_key(name) && !RESERVED.contains(&name.as_str()) {
                    self.err(path, format!("unknown param `{name}`"));
                }
            }
            ExprNode::Index(name) => {
                if !scope.indices.contains(&name.as_str()) && !scope.fields.contains(name.as_str()) {
                    self.err(path, format!("index `{name}` not in scope"));
                }
            }
            ExprNode::Ref(name) => {
                if scope.lookup(name).is_none() && !scope.fields.contains(name.as_str()) {
                    self.err(path, format!("binding `{name}` not in scope"));
                }
            }
            ExprNode::At { name, index } => self.at(name, index, path, scope, st, binding),
            ExprNode::Draw(d) => self.distref(&d.dist, path, scope, st),
            ExprNode::Elem { array, index } => {
                if !scope.arrays.contains(array.as_str()) {
                    self.array(array, "elem", path, false);
                }
                self.expr(index, &p(path, &["index"]), scope, st, None);
                self.int(index, &p(path, &["index"]), scope);
            }
            ExprNode::Len(name) => {
                if !scope.arrays.contains(name.as_str()) {
                    self.array(name, "len", path, false);
                }
            }
            // of an array a `holds` or a `set` bound alone (contract 0.28); as check.py's
            ExprNode::Run { array, from: at } | ExprNode::Below { array, bound: at } => {
                let (what, key) = if matches!(node, ExprNode::Run { .. }) { ("run", "from") } else { ("below", "bound") };
                if !scope.sets.contains(array.as_str()) {
                    self.err(path, format!("{what}: `{array}` is no array a `holds` or a `set` bound before it (V33)"));
                }
                self.expr(at, &p(path, &[key]), scope, st, None);
                self.int(at, &p(path, &[key]), scope);
            }
            ExprNode::Now(_) => {
                if st.timeline.is_none() {
                    self.err(path, "now: outside a timeline, where nothing is planned (V30)");
                }
            }
            // where a clock's value may go is V46's, judged over the document (`v46_clock`)
            ExprNode::Clock(_) => {}
            ExprNode::Word(_) => self.err(path, "word: outside a namespace's `content` (V48)"),
            ExprNode::Field(name) => self.err(path, format!("field `{name}`: outside a namespace's `content` (V48)")),
            ExprNode::DemandNow(_) => {
                if st.timeline.is_none() {
                    self.err(path, "demand_now: outside a timeline, where nothing is planned (V41)");
                } else if let Some((what, _)) = st.op_body {
                    self.err(path, format!("demand_now: in {what}, a lane of ops alone with no demand clock of its own (V41)"));
                }
            }
            ExprNode::Cached(a) => {
                if !st.in_order {
                    self.err(path, format!("cached `{}`: outside a cache's `order` (V33)", a.name()));
                }
            }
            // a cache's fill (contract 0.29): on a lane of the timeline that declares it, at the
            // lane's planned instant, or in the cache's own `evict`; as check.py's
            ExprNode::Used(cr) | ExprNode::Entries(cr) => {
                let what = if matches!(node, ExprNode::Used(_)) { "used" } else { "entries" };
                let c = cr.name();
                match st.in_evict {
                    Some(own) if own != c => self.err(path, format!("{what}: cache `{c}` in the `evict` of cache `{own}`, which reads its own alone (V33)")),
                    Some(_) if cr.index().is_some() => self.err(path, format!("{what}: an `index` in the `evict` of cache `{c}`, which reads the member it ticks (V33)")),
                    Some(_) => {}
                    None => {
                        if let Some(e) = cr.index() {
                            let ip = p(path, &[what, "index"]);
                            self.expr(e, &ip, scope, st, None);
                            self.int(e, &ip, scope);
                        }
                        if !st.caches.contains_key(c) {
                            self.err(path, format!("{what}: no timeline declares cache `{c}` around it (V33)"));
                        }
                        self.reads_state(what, path, st);
                    }
                }
            }
            ExprNode::Victim(_) => {
                if !st.in_on_evict {
                    self.err(path, "victim: outside a cache's `on_evict` body (V35)");
                }
            }
            ExprNode::Member(_) => {
                if !st.in_on_evict {
                    self.err(path, "member: outside a cache's `on_evict` body (V35)");
                }
            }
            ExprNode::Published(arg) => {
                self.reads_state("published", path, st);
                self.in_timeline(arg.timeline(), "published", path, st);
                if let Some(g) = arg.group() {
                    self.expr(g, &p(path, &["group"]), scope, st, None);
                    self.int(g, &p(path, &["group"]), scope);
                }
            }
            ExprNode::Entry { timeline, group, index, key } => {
                self.reads_state("entry", path, st);
                if let Some(g) = group {
                    self.expr(g, &p(path, &["group"]), scope, st, None);
                    self.int(g, &p(path, &["group"]), scope);
                }
                if self.in_timeline(timeline, "entry", path, st) && !st.timeline.as_ref().is_some_and(|(_, k)| k.contains(key.as_str())) {
                    self.err(path, format!("entry: timeline `{timeline}` publishes no `{key}` (V30)"));
                }
                self.expr(index, &p(path, &["index"]), scope, st, None);
                self.int(index, &p(path, &["index"]), scope);
            }
            ExprNode::Prev { name, init } => {
                let level = if scope.forward.contains(name.as_str()) {
                    Some(scope.bindings.len() - 1)
                } else {
                    scope.bindings.iter().rposition(|b| b.contains_key(name.as_str()))
                };
                match level {
                    None => self.err(path, format!("prev: no `let` of `{name}` in scope (V31)")),
                    Some(l) if !scope.loop_body[l] => self.err(path, format!("prev: `{name}` is not bound directly in a loop's body, so it has no previous iteration (V31)")),
                    Some(l) if scope.forks[l + 1..].contains(&true) => self.err(path, format!("prev: `{name}` is bound in a loop outside the `parallel`, `loader`, or `timeline` it is read in, whose sub-actors have not walked that loop; bind the `prev` with a `let` before the fork and read that (V31)")),
                    Some(_) => {}
                }
                if scope.unpositional.get(name.as_str()) == Some(&"V33") {
                    self.err(path, format!("prev: `{name}` is bound by a `store`, not a `let` (V31)"));
                }
                self.expr(init, &p(path, &["init"]), scope, st, None);
            }
            ExprNode::Fresh(f) => {
                self.expr(&f.n, &p(path, &["fresh"]), scope, st, None);
                self.int(&f.n, &p(path, &["fresh"]), scope);
            }
            ExprNode::Shared { id, n } => {
                for (k, e) in [("id", id), ("n", n)] {
                    self.expr(e, &p(path, &[k]), scope, st, None);
                    self.int(e, &p(path, &[k]), scope);
                }
            }
            ExprNode::Prefix([s, k]) => {
                self.expr(s, &p(path, &["0"]), scope, st, None);
                self.seq_arg(s, "prefix", &p(path, &["0"]), scope);
                self.expr(k, &p(path, &["1"]), scope, st, None);
                self.int(k, &p(path, &["1"]), scope);
            }
            ExprNode::Cat(a) => {
                for (i, x) in a.iter().enumerate() {
                    self.expr(x, &p(path, &[&i.to_string()]), scope, st, None);
                    self.seq_arg(x, "cat", &p(path, &[&i.to_string()]), scope);
                }
            }
            ExprNode::SeqLen(s) => {
                self.expr(s, path, scope, st, None);
                self.seq_arg(s, "seq_len", path, scope);
            }
            ExprNode::Permute(pm) => {
                // V49: integer operands; a literal `n` below 1 or `at` below 0 refused here, an
                // expression's at the run
                for (k, e) in [("n", &pm.n), ("seed", &pm.seed), ("at", &pm.at)] {
                    self.expr(e, &p(path, &[k]), scope, st, None);
                    self.int(e, &p(path, &[k]), scope);
                }
                if let Expr::Lit(Literal::Int(n)) = pm.n {
                    if n < 1 {
                        self.err(&p(path, &["n"]), format!("permute: n {n}, not at least 1 (V49)"));
                    }
                }
                if let Expr::Lit(Literal::Int(a)) = pm.at {
                    if a < 0 {
                        self.err(&p(path, &["at"]), format!("permute: at {a}, not at least 0 (V49)"));
                    }
                }
            }
            // V51 (contract 0.43): a glob that parses, on a handle that names one path
            ExprNode::NameMatches(nm) => {
                if let Err(why) = crate::glob::Glob::parse(&nm.glob) {
                    self.err(&p(path, &["glob"]), format!("name_matches: `{}`: {why} (V51)", nm.glob));
                }
                match self.nameless_handle(&nm.of, scope, &mut HashSet::new()) {
                    Some(k) => self.err(&p(path, &["of"]), format!("name_matches: `of` names an object or a file, not {k} (V51)")),
                    None => self.handle(&nm.of, &p(path, &["of"]), scope, st),
                }
            }
            // V52 (contract 0.43): bounds or keys fixed before the run, in order where literal;
            // a value an entry; `else` where a miss can be; the arms of one kind
            ExprNode::Table(t) => self.table(t, path, scope, st, binding),
            ExprNode::ChunkKey { seq, chunk, per } => {
                self.expr(seq, &p(path, &["seq"]), scope, st, None);
                self.seq_arg(seq, "chunk_key", &p(path, &["seq"]), scope);
                for (k, e) in [("chunk", chunk), ("per", per)] {
                    self.expr(e, &p(path, &[k]), scope, st, None);
                    self.int(e, &p(path, &[k]), scope);
                }
            }
            ExprNode::Sum(name) => self.array(name, "sum", path, true),
            ExprNode::Size(h) | ExprNode::Offset(h) | ExprNode::UnitIndex(h) | ExprNode::Units(h) | ExprNode::Chunks(h) => self.handle(h, path, scope, st),
            ExprNode::Count(name) => {
                if !self.ast.datasets.contains_key(name) {
                    self.err(path, format!("unknown dataset `{name}`"));
                }
            }
            ExprNode::Dirs(name) => {
                if !matches!(self.ast.datasets.get(name), Some(d) if d.layout != Layout::Array) {
                    self.err(path, format!("`dirs` needs a dataset named by ids, not an `array`: got `{name}`"));
                }
            }
            ExprNode::Cond(c) => {
                self.expr(&c.test, &p(path, &["if"]), scope, st, None);
                self.typed(&c.test, &p(path, &["if"]), scope, "a condition", NOT_CONDITION);
                self.exprlike(&c.then, &p(path, &["then"]), scope, st, binding);
                self.exprlike(&c.otherwise, &p(path, &["else"]), scope, st, binding);
            }
            // V27: an operand of arithmetic is a number
            ExprNode::Add(a) | ExprNode::Sub(a) | ExprNode::Mul(a) | ExprNode::Div(a) | ExprNode::Mod(a) | ExprNode::CeilDiv(a)
            | ExprNode::Min(a) | ExprNode::Max(a) => {
                for (i, x) in a.iter().enumerate() {
                    self.expr(x, &p(path, &[&i.to_string()]), scope, st, None);
                    self.typed(x, &p(path, &[&i.to_string()]), scope, "a number", NOT_OPERAND);
                }
            }
            ExprNode::Eq(a) | ExprNode::Ne(a) | ExprNode::Lt(a) | ExprNode::Le(a) | ExprNode::Gt(a) | ExprNode::Ge(a) => {
                for (i, x) in a.iter().enumerate() {
                    self.expr(x, &p(path, &[&i.to_string()]), scope, st, None);
                }
                let name = match node {
                    ExprNode::Eq(_) => "eq",
                    ExprNode::Ne(_) => "ne",
                    ExprNode::Lt(_) => "lt",
                    ExprNode::Le(_) => "le",
                    ExprNode::Gt(_) => "gt",
                    _ => "ge",
                };
                self.compared(name, a, path, scope);
            }
            // V27: and of `and`, `or`, `not` a condition
            ExprNode::And(a) | ExprNode::Or(a) => {
                if a.len() < 2 {
                    self.err(path, "and/or need at least two operands");
                }
                for (i, x) in a.iter().enumerate() {
                    self.expr(x, &p(path, &[&i.to_string()]), scope, st, None);
                    self.typed(x, &p(path, &[&i.to_string()]), scope, "a condition", NOT_CONDITION);
                }
            }
            ExprNode::Neg(x) => {
                self.expr(x, path, scope, st, None);
                self.typed(x, path, scope, "a number", NOT_OPERAND);
            }
            ExprNode::Not(x) => {
                self.expr(x, path, scope, st, None);
                self.typed(x, path, scope, "a condition", NOT_CONDITION);
            }
            ExprNode::Actor(_) => {}
        }
    }

    fn at(&mut self, name: &'a str, idx: &'a Expr, path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>, binding: Option<&'a str>) {
        if scope.lookup(name).is_none() && !scope.forward.contains(name) {
            self.err(path, format!("`at` names unknown binding `{name}`"));
        }
        let Some(loop_index) = scope.indices.last().copied() else {
            self.err(path, "`at` outside any loop");
            return;
        };
        let ok = match idx {
            Expr::Node(n) => match n.as_ref() {
                ExprNode::Sub([a, b]) => {
                    matches!(a, Expr::Node(m) if matches!(m.as_ref(), ExprNode::Index(i) if i == loop_index)) && self.at_least(b, 1, scope)
                }
                _ => false,
            },
            _ => false,
        };
        // a binding of the same loop body: the one being defined, or any `let` of this body
        if (binding == Some(name) || scope.forward.contains(name)) && !ok {
            self.err(path, format!("`{name} @` names a binding of this loop body, so its index must be {{sub: [{{index: {loop_index}}}, e]}} with e provably >= 1"));
        }
        if scope.unpositional.get(name) == Some(&"V33") {
            self.err(path, format!("`{name} @`: it is bound by a `store`, whose value is the one the step being walked sees, which `@` cannot recompute at another index (V33)"));
        } else if scope.unpositional.get(name) == Some(&"V33r") {
            self.err(path, format!("`{name} @`: its definition reads `run`, `below`, `used`, or `entries`, what a cache holds as the step being walked sees it, which `@` cannot recompute at another index; carry it with `prev` (V33)"));
        } else if scope.unpositional.get(name) == Some(&"V33a") {
            self.err(path, format!("`{name} @`: its definition reads `elem` or `len` of an array bound in its loop, the one the step being walked sees, which `@` cannot recompute at another index; carry it with `prev` (V33)"));
        } else if let Some(rule) = scope.unpositional.get(name) {
            self.err(path, format!("`{name} @`: its definition reads `published`, `entry`, `now`, or `prev`, whose value is the one the step being walked sees, which `@` cannot recompute at another index; carry it with `prev` ({rule})"));
        }
        // of two `let`s of one name in this body, which one an `at` reads is not defined
        if scope.twice.contains(name) {
            self.err(path, format!("`{name} @` names a binding this body defines more than once, so which one it reads is not defined"));
        }
        self.expr(idx, &p(path, &["index"]), scope, st, None);
        self.int(idx, &p(path, &["index"]), scope);
    }

    /// `e` provably ≥ `k`, `k` ∈ {0, 1} (rule V3): a literal ≥ k; a `ref`, `param`, or `draw` whose distribution has
    /// min ≥ k; `add` of a term ≥ k and a term ≥ 0. For k = 0 also any `mod` (Euclidean: in `[0, |b|)`) and an index
    /// of `scope.nonneg_indices`. Judged on the document: parameter defaults, not the values a run was given; a
    /// required parameter passes on the document (contract 0.13) and is judged on the value `check_given` is given.
    fn at_least(&self, e: &'a Expr, k: i64, scope: &Scope<'a>) -> bool {
        self.at_least_seen(e, k, scope, &mut HashMap::new())
    }

    /// `at_least`; `seen` holds each value judged below the first, by its place and `k`: a sum
    /// asks for its terms at `k` and at 0, so judging one anew each time doubled the work with
    /// every term, and a value met again while it is judged is defined through itself, so proves
    /// nothing (RC2).
    fn at_least_seen(&self, e: &'a Expr, k: i64, scope: &Scope<'a>, seen: &mut Seen) -> bool {
        let Expr::Node(_) = e else { return self.at_least_of(e, k, scope, seen) };
        let at = (e as *const Expr, k);
        if let Some(&known) = seen.get(&at) {
            return known;
        }
        seen.insert(at, false);
        let known = self.at_least_of(e, k, scope, seen);
        seen.insert(at, known);
        known
    }

    fn at_least_of(&self, e: &'a Expr, k: i64, scope: &Scope<'a>, seen: &mut Seen) -> bool {
        match e {
            Expr::Lit(Literal::Int(n)) => *n >= k,
            Expr::Lit(Literal::Float(x)) => *x >= k as f64,
            Expr::Lit(_) => false,
            Expr::Node(n) => match n.as_ref() {
                ExprNode::Ref(name) => match scope.lookup(name) {
                    Some(ExprLike::Expr(v)) => self.at_least_seen(v, k, scope, seen),
                    Some(ExprLike::Dist(d)) => self.dist_at_least(d, k, scope, seen),
                    _ => false,
                },
                ExprNode::Param(name) => {
                    let value = self.given.and_then(|g| g.get(name.as_str())).or_else(|| self.ast.params.get(name).and_then(|p| p.default.as_ref()));
                    match value {
                        Some(PValue::Dist(d)) => self.dist_at_least(d, k, scope, seen),
                        // a required parameter with no value yet: judged when one is given (contract 0.13)
                        None => self.ast.params.get(name).is_some_and(|p| p.default.is_none()),
                        _ => false,
                    }
                }
                ExprNode::Draw(d) => self.distref_at_least(&d.dist, k, scope, seen),
                ExprNode::Add([a, b]) => {
                    (self.at_least_seen(a, k, scope, seen) && self.at_least_seen(b, 0, scope, seen)) || (self.at_least_seen(a, 0, scope, seen) && self.at_least_seen(b, k, scope, seen))
                }
                ExprNode::Mod(_) | ExprNode::Permute(_) if k == 0 => true,
                ExprNode::Index(i) if k == 0 => scope.nonneg_indices.contains(i.as_str()),
                _ => false,
            },
        }
    }

    fn distref_at_least(&self, d: &'a DistRef, k: i64, scope: &Scope<'a>, seen: &mut Seen) -> bool {
        match d {
            DistRef::Dist(d) => self.dist_at_least(d, k, scope, seen),
            DistRef::Expr(e) => self.at_least_seen(e, k, scope, seen),
        }
    }

    fn dist_at_least(&self, d: &'a Dist, k: i64, scope: &Scope<'a>, seen: &mut Seen) -> bool {
        let lit_ge = |e: &Expr| matches!(e, Expr::Lit(Literal::Int(n)) if *n >= k) || matches!(e, Expr::Lit(Literal::Float(x)) if *x >= k as f64);
        match d {
            Dist::Uniform { lo, .. } => lit_ge(lo),
            // the runner clamps to `min` and then to `max`, so `min` bounds a draw only when no
            // `max` below it can win: none, or one whose value in effect is known and not below
            Dist::Normal { min: Some(m), max, .. } | Dist::Lognormal { min: Some(m), max, .. } => {
                lit_ge(m)
                    && match max {
                        None => true,
                        Some(x) => matches!((self.number(m), self.number(x)), (Some(lo), Some(hi)) if hi >= lo),
                    }
            }
            Dist::Normal { .. } | Dist::Lognormal { .. } => false,
            Dist::Empirical { values, .. } => values.iter().all(|v| match v {
                Literal::Int(n) => *n >= k,
                Literal::Float(x) => *x >= k as f64,
                _ => false,
            }),
            // a `none` arm draws no number, so at least one arm must draw one
            Dist::Mixture(arms) => {
                arms.iter().any(|a| a.dist.is_some()) && arms.iter().all(|a| a.dist.as_ref().map_or(true, |d| self.distref_at_least(d, k, scope, seen)))
            }
            Dist::Const(e) => self.at_least_seen(e, k, scope, seen),
            _ => false,
        }
    }

    /// The number an expression is known to be: a literal, or a `param` whose value in effect
    /// (given, else the default) is a number. Anything else is not known before the run.
    fn number(&self, e: &Expr) -> Option<f64> {
        self.number_lit(e).map(Number::value)
    }

    fn number_lit(&self, e: &Expr) -> Option<Number> {
        let l = match e {
            Expr::Lit(l) => l,
            Expr::Node(n) => match n.as_ref() {
                ExprNode::Param(name) => match self.given.and_then(|g| g.get(name.as_str())).or_else(|| self.ast.params.get(name).and_then(|p| p.default.as_ref())) {
                    Some(PValue::Scalar(l)) => l,
                    _ => return None,
                },
                _ => return None,
            },
        };
        match l {
            Literal::Int(n) => Some(Number::Int(*n)),
            Literal::Float(x) => Some(Number::Float(*x)),
            _ => None,
        }
    }

    /// `min` above `max` on a `normal` or `lognormal`: the runner clamps to `min` and then to
    /// `max`, so every draw is `max` and the declared minimum is a lie rule V3 would believe.
    /// Compared as the clamp compares, in f64 (2^53 + 1 is not above 2^53 there); the values
    /// printed as check.py prints them (`1e+20`, `1e-05`).
    fn bounds(&mut self, kind: &str, min: Option<&Expr>, max: Option<&Expr>, path: &P) {
        let (Some(lo), Some(hi)) = (min.and_then(|e| self.number_lit(e)), max.and_then(|e| self.number_lit(e))) else {
            return;
        };
        if lo.value() > hi.value() {
            self.err(path, format!("{kind}: min {} is above max {}", lo.text(), hi.text()));
        }
    }

    /// Rule V25: a dataset's `size` (not an `array`'s, which the runner clamps to `[0, slot]`)
    /// that can be below 0 where the document shows it: a number known below 0 (rounded as
    /// the runner rounds), or a distribution unbounded below (a `normal` without `min`).
    /// Judged on the parameter values in effect; what cannot be known is left to the
    /// runner, which refuses a negative size when it draws one.
    fn size_not_negative(&mut self, size: &DistRef, path: &P) {
        let least = match size {
            DistRef::Dist(d) => self.least_dist(d),
            DistRef::Expr(e) => self.least_expr(e),
        };
        match least {
            Some(Least::Unbounded) => self.err(path, "a size below 0: the distribution is unbounded below; give it a `min` of 0 or more (V25)"),
            // an overflow (`mul` past f64) or an undefined value (`inf - inf`): no size at all
            Some(Least::Known(v)) if !v.is_finite() => self.err(path, "a size that is not a finite number (V25)"),
            // every digit of the rounded value, as check.py prints it: never saturated at i64
            Some(Least::Known(v)) if v.round() < 0.0 => self.err(path, format!("a size below 0: it can be {:.0} (V25)", v.round())),
            _ => {}
        }
    }

    /// The value an expression is known to have: a number (`number`), or `add`, `sub`, `mul`,
    /// `min`, `max`, `neg` of known values.
    fn exact(&self, e: &Expr) -> Option<f64> {
        let Expr::Node(n) = e else {
            return self.number(e);
        };
        Some(match n.as_ref() {
            ExprNode::Param(_) => return self.number(e),
            ExprNode::Add([a, b]) => self.exact(a)? + self.exact(b)?,
            ExprNode::Sub([a, b]) => self.exact(a)? - self.exact(b)?,
            ExprNode::Mul([a, b]) => self.exact(a)? * self.exact(b)?,
            ExprNode::Min([a, b]) => least_of(self.exact(a)?, self.exact(b)?),
            ExprNode::Max([a, b]) => most_of(self.exact(a)?, self.exact(b)?),
            ExprNode::Neg(x) => -self.exact(x)?,
            _ => return None,
        })
    }

    /// The least an expression can be: its known value, or a parameter's distribution's least.
    fn least_expr(&self, e: &Expr) -> Option<Least> {
        if let Expr::Node(n) = e {
            if let ExprNode::Param(name) = n.as_ref() {
                if let Some(PValue::Dist(d)) = self.given.and_then(|g| g.get(name.as_str())).or_else(|| self.ast.params.get(name).and_then(|p| p.default.as_ref())) {
                    return self.least_dist(d);
                }
            }
        }
        self.exact(e).map(Least::Known)
    }

    /// The least a distribution draws, when the document shows it (`None` when it does not).
    fn least_dist(&self, d: &Dist) -> Option<Least> {
        match d {
            Dist::Const(e) => self.least_expr(e),
            Dist::Uniform { lo, .. } => Some(Least::Known(self.exact(lo)?)),
            Dist::Uniform64 {} => Some(Least::Unbounded),
            Dist::Normal { mean, sd, min, max } => {
                let raw = if self.exact(sd)? == 0.0 { Least::Known(self.exact(mean)?) } else { Least::Unbounded };
                self.clamped(raw, min.as_deref(), max.as_deref())
            }
            Dist::Lognormal { median, min, max, .. } => {
                let m = self.exact(median)?;
                let raw = if m < 0.0 { Least::Unbounded } else { Least::Known(0.0) };
                self.clamped(raw, min.as_deref(), max.as_deref())
            }
            Dist::Empirical { values, .. } => {
                let mut least: Option<f64> = None;
                for v in values {
                    let x = match v {
                        Literal::Int(n) => *n as f64,
                        Literal::Float(x) => *x,
                        _ => return None,
                    };
                    least = Some(least.map_or(x, |l| l.min(x)));
                }
                least.map(Least::Known)
            }
            // the arms that can be drawn: any one not a finite number is no finite size, whatever
            // the order of the arms; else any one unbounded or below 0 is; else every one known
            Dist::Mixture(arms) => {
                let (mut least, mut unknown, mut unbounded) = (None::<f64>, false, false);
                for d in arms.iter().filter(|a| a.weight > 0.0).filter_map(|a| a.dist.as_ref()) {
                    let l = match d {
                        DistRef::Dist(d) => self.least_dist(d),
                        DistRef::Expr(e) => self.least_expr(e),
                    };
                    match l {
                        Some(Least::Unbounded) => unbounded = true,
                        Some(Least::Known(x)) if !x.is_finite() => return Some(Least::Known(f64::NAN)),
                        Some(Least::Known(x)) => least = Some(least.map_or(x, |l| l.min(x))),
                        None => unknown = true,
                    }
                }
                if unbounded {
                    return Some(Least::Unbounded);
                }
                match least {
                    Some(x) if x.round() < 0.0 || !unknown => Some(Least::Known(x)),
                    _ => None,
                }
            }
            Dist::Zipf { .. } | Dist::Hotset { .. } => None,
        }
    }

    /// A draw's least after the runner's clamp to `min` and then to `max`.
    fn clamped(&self, raw: Least, min: Option<&Expr>, max: Option<&Expr>) -> Option<Least> {
        let mut least = raw;
        if let Some(m) = min {
            let m = self.exact(m)?;
            least = Least::Known(match least {
                Least::Unbounded => m,
                Least::Known(v) => most_of(v, m),
            });
        }
        if let Some(m) = max {
            least = match (least, self.exact(m)) {
                (Least::Unbounded, _) => Least::Unbounded,
                (Least::Known(v), Some(m)) => Least::Known(least_of(v, m)),
                (Least::Known(_), None) => return None,
            };
        }
        Some(least)
    }

    fn handle(&mut self, h: &'a Handle, path: &P, scope: &Scope<'a>, st: &mut ActorState<'a>) {
        match h {
            Handle::Ref(name) => {
                if scope.lookup(name).is_none() {
                    self.err(path, format!("handle binding `{name}` not in scope"));
                } else if !scope.fields.contains(name.as_str()) {
                    // V27: a handle position names a binding to a handle (RC1 review: `let x = 1`
                    // then a write on `{ref: x}` passed and failed at run, "`x` is a int")
                    if let Some(k) = scope.kind_of(name).filter(|k| *k != "handle") {
                        self.err(path, format!("expected a handle, got {} (V27)", kind_name(k)));
                    }
                }
            }
            Handle::File(f) => {
                match (&f.dataset, &f.id, &f.of) {
                    (Some(ds), Some(id), None) => {
                        if !self.ast.datasets.contains_key(ds) {
                            self.err(path, format!("unknown dataset `{ds}`"));
                        }
                        self.expr(id, &p(path, &["id"]), scope, st, None);
                        self.int(id, &p(path, &["id"]), scope);
                    }
                    (None, None, Some(of)) => self.handle(of, &p(path, &["of"]), scope, st),
                    _ => self.err(path, "file handle needs either {dataset, id} or {of}"),
                }
                if let Some(e) = &f.chunk {
                    self.expr(e, &p(path, &["chunk"]), scope, st, None);
                    self.int(e, &p(path, &["chunk"]), scope);
                }
            }
            Handle::Dir { dataset, id } => {
                if !matches!(self.ast.datasets.get(dataset), Some(d) if d.layout != Layout::Array) {
                    self.err(path, format!("`dir` needs a dataset named by ids, not an `array`: got `{dataset}`"));
                }
                self.expr(id, &p(path, &["id"]), scope, st, None);
                self.int(id, &p(path, &["id"]), scope);
            }
            Handle::Object { namespace, fields } => match self.ast.namespaces.get(namespace) {
                None => self.err(path, format!("unknown namespace `{namespace}`")),
                Some(ns) => {
                    if !fields.keys().eq(ns.fields.keys()) {
                        // the sorted names as check.py prints them (`json.dumps`): `["k", "v"]`
                        let list = |names: Vec<&String>| format!("[{}]", names.iter().map(|n| serde_json::to_string(n).unwrap_or_default()).collect::<Vec<_>>().join(", "));
                        self.err(path, format!("object fields {} != namespace fields {}", list(fields.keys().collect()), list(ns.fields.keys().collect())));
                    }
                    for (f, e) in fields {
                        self.expr(e, &p(path, &["fields", f]), scope, st, None);
                        // V27: an `int` field takes an integer or a float, rounded (never a bool); a `str` field a string
                        match ns.fields.get(f) {
                            Some(FieldType::Int) => self.typed(e, &p(path, &["fields", f]), scope, "an integer", NOT_OPERAND),
                            Some(FieldType::Str) => self.typed(e, &p(path, &["fields", f]), scope, "a string", NOT_STRING),
                            None => {}
                        }
                    }
                }
            },
            Handle::Inventory(ds) => match self.ast.datasets.get(ds) {
                None => self.err(path, format!("unknown dataset `{ds}`")),
                Some(d) if d.inventory.is_none() => self.err(path, format!("`inventory` of `{ds}`, which declares none (V22)")),
                Some(_) => {}
            },
            Handle::Consume(ds) => {
                match self.ast.datasets.get(ds) {
                    None => self.err(path, format!("unknown dataset `{ds}`")),
                    Some(d) if !d.access.consumed() => self.err(path, format!("`consume` from `{ds}`, which is `indexed`: its items are looked up by id (`file`, `pick`), never drawn from the shuffle (V21)")),
                    Some(_) => {}
                }
                if scope.indices.is_empty() {
                    self.err(path, "`consume` outside any loop: its position needs an index");
                } else {
                    let seen = self.consumes.entry(ds.as_str()).or_default();
                    if !seen.iter().any(|(q, _)| q == path) {
                        seen.push((path.clone(), scope.count_varies.clone()));
                    }
                }
            }
            Handle::Pick(pk) => {
                if !self.ast.datasets.contains_key(&pk.dataset) {
                    self.err(path, format!("unknown dataset `{}`", pk.dataset));
                }
                if let Some(d) = &pk.dist {
                    self.distref(d, &p(path, &["dist"]), scope, st);
                    self.drawn(d, &p(path, &["dist"]), scope);
                }
            }
            Handle::Unit(u) => {
                self.handle(&u.of, &p(path, &["of"]), scope, st);
                if let Some(e) = &u.index {
                    self.expr(e, &p(path, &["index"]), scope, st, None);
                    self.int(e, &p(path, &["index"]), scope);
                }
            }
            Handle::Column(c) => {
                self.handle(&c.of, &p(path, &["of"]), scope, st);
                self.expr(&c.index, &p(path, &["index"]), scope, st, None);
                self.int(&c.index, &p(path, &["index"]), scope);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Array elements looked at for their kind.
        pub(crate) static SCANNED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// RC4: every use of an element of a parameter array read the whole array for the elements'
    /// kind (a corpus's 2,500 session trees, read at every expression that draws from them).
    #[test]
    fn an_arrays_kind_is_read_once() {
        let uses: Vec<_> = (0..40).map(|i| serde_json::json!({"let": {"name": format!("x{i}"), "value": {"add": [1, {"elem": {"array": "a", "index": 0}}]}}})).collect();
        let doc = serde_json::json!({"ast": "0.36", "name": "t", "doc": "t", "params": {"a": {"default": vec![7; 500]}}, "datasets": {}, "actors": {"app": {"body": uses}}});
        let ast: Ast = crate::ast::parse(&doc.to_string()).unwrap();
        SCANNED.with(|c| c.set(0));
        assert_eq!(check(&ast), Vec::<String>::new());
        assert_eq!(SCANNED.with(|c| c.get()), 500);
    }
}

//! The run's clock in an abstract (contract 0.41, rule V46; `DESIGN_REVIEW.md` §3.100,
//! "Contract 0.41 proposed", P3′): `clock` is read outside a timeline alone, and its value,
//! through `let`s alone, reaches an `emit`'s `value` and nothing else (no op, count, condition,
//! draw, or binding read by one), added and subtracted only. An emit's value is a duration (its
//! readings net 0) or an instant (net 1), an instant reduced by `min` or `max`. So the plan stays
//! a function of the abstract, its parameters, the seeds, and the counts.
//!
//! The rule is judged over the document as written, its JSON, as `schema/check.py`'s
//! `v46_clock` judges it: a name is bound once in a document (V38), so a clock's names are found
//! by name. `annotate` marks each `emit` of the typed tree timed or an instant for the run.

use crate::ast::{Ast, Expr, ExprNode, Node, Reduce};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

/// The run's start on this host's wall clock (`wall_ns`), Unix nanoseconds: rank 0's start gate, the same
/// number on every host (`Tcp::ready`), so a reading on host r less r's clock offset from rank
/// 0 is on rank 0's clock.
static ORIGIN: OnceLock<i64> = OnceLock::new();

/// The wall clock as a run reads it, Unix nanoseconds: the wall clock read once in a process and
/// advanced from then by the monotonic clock (decided 2026-12-16, `DESIGN_REVIEW.md` §3.100,
/// "A run's wall clock, monotonic"). A run's clock, the gate's times, the coordinator's offsets
/// between hosts, and a namespace's `finished` all read it, so a step of a host's wall clock
/// while it runs (a WSL2 host steps its own back 1 to 2 s every 30 to 45 s) never reaches a
/// run's times or its judgements; each host's start is its own wall clock's, and the offsets
/// the coordinator measures put every host on rank 0's. A capture reads the wall clock itself
/// (`run::unix_now`): its times are matched with other tools' logs.
pub fn wall_ns_at(at: std::time::Instant) -> i64 {
    static ANCHOR: OnceLock<(std::time::Instant, i64)> = OnceLock::new();
    let (i0, w0) = *ANCHOR.get_or_init(|| {
        let w = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0);
        (std::time::Instant::now(), w)
    });
    match at.checked_duration_since(i0) {
        Some(d) => w0 + d.as_nanos() as i64,
        None => w0 - i0.duration_since(at).as_nanos() as i64,
    }
}

/// `wall_ns_at` now.
pub fn wall_ns() -> i64 {
    wall_ns_at(std::time::Instant::now())
}

/// `wall_ns` in seconds.
pub fn wall_s() -> f64 {
    wall_ns() as f64 / 1e9
}

fn unix_ns() -> i64 {
    wall_ns()
}

/// Starts the run's clock at `unix_s` (seconds), once; `aeiou run` alone calls it.
pub fn start(unix_s: f64) {
    let _ = ORIGIN.set((unix_s * 1e9).round() as i64);
}

/// The run's clock: nanoseconds since the run's start on this host's wall clock (`wall_ns`), 0 before it
/// starts and under `aeiou dry-run`, which has no clock to read.
pub fn now() -> i64 {
    ORIGIN.get().map_or(0, |o| unix_ns() - o)
}

/// Whether the run's clock has started.
pub fn running() -> bool {
    ORIGIN.get().is_some()
}

/// An `emit`'s values on a host and, merged, over every host (contract 0.41). An instant's least
/// and greatest are kept by rank as well, so rank 0 can put each on its own clock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Emitted {
    pub reduce: Reduce,
    pub instant: bool,
    pub n: u64,
    pub min: i64,
    pub max: i64,
    pub sum: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hist: Option<crate::run::LatHist>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_rank: BTreeMap<i64, (i64, i64)>,
}

impl Emitted {
    pub fn new(reduce: Reduce, instant: bool) -> Emitted {
        Emitted { reduce, instant, n: 0, min: i64::MAX, max: i64::MIN, sum: 0, hist: (reduce == Reduce::Hist).then(Default::default), by_rank: BTreeMap::new() }
    }

    pub fn add(&mut self, v: i64) {
        self.n += 1;
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        self.sum = self.sum.saturating_add(v);
        if let Some(h) = &mut self.hist {
            h.add(v.max(0) as u64);
        }
    }

    pub fn merge(&mut self, o: &Emitted) {
        self.n += o.n;
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
        self.sum = self.sum.saturating_add(o.sum);
        if let (Some(h), Some(g)) = (&mut self.hist, &o.hist) {
            h.merge(g);
        }
        for (r, &(lo, hi)) in &o.by_rank {
            let e = self.by_rank.entry(*r).or_insert((i64::MAX, i64::MIN));
            *e = (e.0.min(lo), e.1.max(hi));
        }
    }

    /// A host's own, once its run has ended: an instant's least and greatest under its rank.
    pub fn seal(&mut self, rank: i64) {
        if self.instant && self.n > 0 {
            let e = self.by_rank.entry(rank).or_insert((i64::MAX, i64::MIN));
            *e = (e.0.min(self.min), e.1.max(self.max));
        }
    }

    /// What the run reports of it, by the name's suffix (`""` for the value itself), in the
    /// emit's own unit: an instant's value on rank 0's clock (each rank's least or greatest less
    /// its offset, nanoseconds, from `offsets`; a rank not there 0) and `raw`, the hosts' own
    /// clocks taken as one; a `hist` its count, mean, quantiles (each its bucket's upper edge, for a
    /// constraint judges it: `LatHist::quantile_at_most`), and greatest.
    pub fn results(&self, offsets: &BTreeMap<i64, i64>) -> Vec<(&'static str, f64)> {
        if self.n == 0 {
            return Vec::new();
        }
        let off = |r: &i64| offsets.get(r).copied().unwrap_or(0);
        match self.reduce {
            Reduce::Min if self.instant => {
                let v = self.by_rank.iter().map(|(r, (lo, _))| lo - off(r)).min().unwrap_or(self.min);
                vec![("", v as f64), ("raw", self.min as f64)]
            }
            Reduce::Max if self.instant => {
                let v = self.by_rank.iter().map(|(r, (_, hi))| hi - off(r)).max().unwrap_or(self.max);
                vec![("", v as f64), ("raw", self.max as f64)]
            }
            Reduce::Min => vec![("", self.min as f64)],
            Reduce::Max => vec![("", self.max as f64)],
            Reduce::Sum => vec![("", self.sum as f64)],
            Reduce::Hist => {
                let h = self.hist.as_ref().expect("a hist's");
                vec![("count", h.count as f64), ("mean", h.mean() as f64), ("p50", h.quantile_at_most(0.5) as f64), ("p90", h.quantile_at_most(0.9) as f64), ("p99", h.quantile_at_most(0.99) as f64), ("max", h.max as f64)]
            }
        }
    }
}

/// A phase's first op issued and last op completed on the run's clock (contract 0.41: the
/// runner's own marks of every phase outside a timeline), by rank once sealed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Marks {
    pub first: i64,
    pub last: i64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_rank: BTreeMap<i64, (i64, i64)>,
}

impl Default for Marks {
    fn default() -> Self {
        Marks { first: i64::MAX, last: i64::MIN, by_rank: BTreeMap::new() }
    }
}

impl Marks {
    pub fn add(&mut self, start: i64, end: i64) {
        self.first = self.first.min(start);
        self.last = self.last.max(end);
    }

    pub fn merge(&mut self, o: &Marks) {
        self.add(o.first, o.last);
        for (r, &(lo, hi)) in &o.by_rank {
            let e = self.by_rank.entry(*r).or_insert((i64::MAX, i64::MIN));
            *e = (e.0.min(lo), e.1.max(hi));
        }
    }

    pub fn seal(&mut self, rank: i64) {
        if self.first <= self.last {
            let e = self.by_rank.entry(rank).or_insert((i64::MAX, i64::MIN));
            *e = (e.0.min(self.first), e.1.max(self.last));
        }
    }

    /// `(start, end)` on rank 0's clock, nanoseconds since the run's start; `None` when no op.
    pub fn span(&self, offsets: &BTreeMap<i64, i64>) -> Option<(i64, i64)> {
        if self.first > self.last {
            return None;
        }
        let off = |r: &i64| offsets.get(r).copied().unwrap_or(0);
        if self.by_rank.is_empty() {
            return Some((self.first, self.last));
        }
        let lo = self.by_rank.iter().map(|(r, (lo, _))| lo - off(r)).min()?;
        let hi = self.by_rank.iter().map(|(r, (_, hi))| hi - off(r)).max()?;
        Some((lo, hi))
    }
}

/// What a clock's value may be combined by.
const CLOCK_OPS: [&str; 3] = ["add", "sub", "neg"];

/// The names whose value reads the clock, each with its readings net (`degree`): every `let`
/// whose value reads `clock` or such a name, to a fixed point.
pub fn names(actors: &Value) -> HashMap<String, i64> {
    fn walk<'v>(v: &'v Value, lets: &mut Vec<(&'v str, &'v Value)>) {
        match v {
            Value::Array(a) => a.iter().for_each(|x| walk(x, lets)),
            Value::Object(o) => {
                if o.len() == 1 {
                    if let Some(Value::Object(l)) = o.get("let") {
                        if let (Some(Value::String(n)), Some(e)) = (l.get("name"), l.get("value")) {
                            lets.push((n, e));
                        }
                    }
                }
                o.values().for_each(|x| walk(x, lets));
            }
            _ => {}
        }
    }
    let mut lets = Vec::new();
    walk(actors, &mut lets);
    // first which names read the clock, to a fixed point; then their readings, again to one (a
    // name's value may read a name found later in the walk), at most one round a binding
    let mut timed: HashMap<String, i64> = HashMap::new();
    loop {
        let more: Vec<String> = lets.iter().filter(|(n, e)| !timed.contains_key(*n) && read(e, &timed).is_some()).map(|(n, _)| n.to_string()).collect();
        if more.is_empty() {
            break;
        }
        timed.extend(more.into_iter().map(|n| (n, 0)));
    }
    for _ in 0..=lets.len() {
        let next: HashMap<String, i64> = timed.keys().map(|n| (n.clone(), lets.iter().find(|(m, _)| m == n).map_or(0, |(_, e)| degree(e, &timed)))).collect();
        if next == timed {
            break;
        }
        timed = next;
    }
    timed
}

/// Whether `v`, the value of the key `key`, is keyed by names a person chose, never by an
/// expression's kind: an object handle's or a namespace's `fields`, a `publish`'s or `demand`'s
/// `values`. A search for a kind skips such a map's keys (RC2: a field named `clock` was taken
/// for the run's), as it does the names of the document's own maps (`params`, `datasets`,
/// `namespaces`, `actors`), which its caller says. As `schema/check.py`'s `name_map`.
fn name_map(key: &str, v: &Value) -> bool {
    matches!(key, "fields" | "values") && v.is_object()
}

/// What in `v` reads the clock, in the document's words (`clock`, or a name of `timed`).
pub fn read(v: &Value, timed: &HashMap<String, i64>) -> Option<String> {
    read_in(v, timed, false)
}

/// `read`; `names` when `v` itself is keyed by names (`name_map`).
fn read_in(v: &Value, timed: &HashMap<String, i64>, names: bool) -> Option<String> {
    match v {
        Value::Array(a) => a.iter().find_map(|x| read(x, timed)),
        Value::Object(o) => {
            if o.len() == 1 && !names {
                let (k, a) = o.iter().next().unwrap();
                match (k.as_str(), a) {
                    ("clock", _) => return Some("clock".into()),
                    ("ref", Value::String(n)) if timed.contains_key(n) => return Some(n.clone()),
                    ("at", Value::Object(at)) => {
                        if let Some(Value::String(n)) = at.get("ref") {
                            if timed.contains_key(n) {
                                return Some(n.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
            o.iter().find_map(|(k, x)| read_in(x, timed, !names && name_map(k, x)))
        }
        _ => None,
    }
}

/// The first expression kind other than `add`, `sub`, and `neg` that takes a clock's value as an
/// operand.
pub fn combined(v: &Value, timed: &HashMap<String, i64>) -> Option<String> {
    match v {
        Value::Array(a) => a.iter().find_map(|x| combined(x, timed)),
        Value::Object(o) if o.len() == 1 => {
            let (k, a) = o.iter().next().unwrap();
            if matches!(k.as_str(), "clock" | "ref" | "at") {
                return None;
            }
            if !CLOCK_OPS.contains(&k.as_str()) && read(a, timed).is_some() {
                return Some(k.clone());
            }
            combined(a, timed)
        }
        _ => None,
    }
}

/// A value's clock readings, net: `clock` 1, a timed name its own, `add` the sum, `sub` the
/// difference, `neg` the negation, anything else 0.
pub fn degree(v: &Value, timed: &HashMap<String, i64>) -> i64 {
    let Value::Object(o) = v else { return 0 };
    if o.len() != 1 {
        return 0;
    }
    let (k, a) = o.iter().next().unwrap();
    let two = |a: &Value| match a {
        Value::Array(x) if x.len() == 2 => (degree(&x[0], timed), degree(&x[1], timed)),
        _ => (0, 0),
    };
    match k.as_str() {
        "clock" => 1,
        "ref" => a.as_str().and_then(|n| timed.get(n)).copied().unwrap_or(0),
        "at" => a.get("ref").and_then(|n| n.as_str()).and_then(|n| timed.get(n)).copied().unwrap_or(0),
        "add" => {
            let (x, y) = two(a);
            x + y
        }
        "sub" => {
            let (x, y) = two(a);
            x - y
        }
        "neg" => -degree(a, timed),
        _ => 0,
    }
}

/// Whether an object anywhere in `v` has the key `key` alone: an expression of that kind;
/// `names` when `v` itself is keyed by names (`name_map`). As `schema/check.py`'s `_has_key`.
fn has_key(v: &Value, key: &str, names: bool) -> bool {
    match v {
        Value::Array(a) => a.iter().any(|x| has_key(x, key, false)),
        Value::Object(o) => (!names && o.len() == 1 && o.contains_key(key)) || o.iter().any(|(k, x)| has_key(x, key, !names && name_map(k, x))),
        _ => false,
    }
}

/// The document's maps, each keyed by names, which hold every expression in it.
const MAPS: [&str; 4] = ["params", "datasets", "namespaces", "actors"];

/// Whether an expression of kind `key` stands anywhere in the document `doc` (RC2: a `permute` in
/// a namespace's `size` was not seen, and the document carried a version without it). As
/// `schema/check.py`'s `_uses`.
pub fn uses(doc: &Value, key: &str) -> bool {
    MAPS.iter().any(|m| has_key(&doc[*m], key, true))
}

/// Whether an actor of `doc` holds a `word`: a content's is its own, and one anywhere else is
/// refused (V48).
pub fn word_in_actors(doc: &Value) -> bool {
    has_key(&doc["actors"], "word", true)
}

/// Whether the document `doc` anywhere reads one of the parameters `params` (`{param: NAME}`).
/// As `schema/check.py`'s `_reads_param` over the document's maps.
pub fn reads_param(doc: &Value, params: &[&str]) -> bool {
    fn walk(v: &Value, params: &[&str], names: bool) -> bool {
        match v {
            Value::Array(a) => a.iter().any(|x| walk(x, params, false)),
            Value::Object(o) => {
                (!names && o.len() == 1 && o.get("param").and_then(|p| p.as_str()).is_some_and(|p| params.contains(&p)))
                    || o.iter().any(|(k, x)| walk(x, params, !names && name_map(k, x)))
            }
            _ => false,
        }
    }
    MAPS.iter().any(|m| walk(&doc[*m], params, true))
}

/// V46's refusals of the document `doc`, each `path: message` with the document's path.
pub fn v46(doc: &Value) -> Vec<String> {
    let mut out = Vec::new();
    // what is fixed before a run starts reads no clock: a parameter, a dataset, a namespace, an
    // actor's count (RC2)
    let fixed = |v: &Value, path: &[&str], out: &mut Vec<String>| {
        if has_key(v, "clock", name_map(path[path.len() - 1], v)) {
            out.push(format!("{}: clock: outside an actor's body, where the run is not yet running: what is fixed before a run never follows its time; read it in a `let` of a body, for an `emit` (V46)", path.join("/")));
        }
    };
    for (name, p) in doc["params"].as_object().into_iter().flatten() {
        fixed(p, &["params", name], &mut out);
    }
    for m in ["datasets", "namespaces"] {
        for (name, d) in doc[m].as_object().into_iter().flatten() {
            for (key, v) in d.as_object().into_iter().flatten() {
                fixed(v, &[m, name, key], &mut out);
            }
        }
    }
    let Some(Value::Object(actors)) = doc.get("actors") else { return out };
    let timed = names(&doc["actors"]);
    for (aname, actor) in actors {
        fixed(&actor["count"], &["actors", aname, "count"], &mut out);
        if let Some(Value::Array(body)) = actor.get("body") {
            stmts(body, &["actors".into(), aname.clone(), "body".into()], false, &timed, &mut out);
        }
    }
    out
}

fn stmts(nodes: &[Value], path: &[String], in_tl: bool, timed: &HashMap<String, i64>, out: &mut Vec<String>) {
    for (i, node) in nodes.iter().enumerate() {
        let Some(o) = node.as_object() else { continue };
        let Some((kind, a)) = o.iter().next() else { continue };
        let Some(a) = a.as_object() else { continue };
        let mut p = path.to_vec();
        p.push(i.to_string());
        p.push(kind.clone());
        let tl = in_tl || kind == "timeline";
        for (key, v) in a {
            let mut q = p.clone();
            q.push(key.clone());
            match (key.as_str(), v) {
                ("body" | "then" | "else", Value::Array(b)) => stmts(b, &q, tl, timed, out),
                ("op", _) if kind == "answer" => stmts(std::slice::from_ref(v), &q, tl, timed, out),
                ("caches", Value::Array(cs)) if kind == "timeline" => {
                    // an eviction body's statements, and every other value of a cache, which the
                    // plan follows (RC3: a `capacity` that read the clock passed)
                    for (j, c) in cs.iter().enumerate() {
                        let at = |keys: &[&str]| -> Vec<String> { q.iter().cloned().chain([j.to_string()]).chain(keys.iter().map(|k| k.to_string())).collect() };
                        for (part, x) in c.as_object().into_iter().flatten() {
                            if part != "on_evict" {
                                field(kind, a, part, x, &at(&[part]), true, timed, out);
                                continue;
                            }
                            for (k2, y) in x.as_object().into_iter().flatten() {
                                match y {
                                    Value::Array(b) if k2 == "body" => stmts(b, &at(&[part, k2]), true, timed, out),
                                    _ => field(kind, a, k2, y, &at(&[part, k2]), true, timed, out),
                                }
                            }
                        }
                    }
                }
                _ => field(kind, a, key, v, &q, tl, timed, out),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn field(kind: &str, a: &serde_json::Map<String, Value>, key: &str, v: &Value, p: &[String], in_tl: bool, timed: &HashMap<String, i64>, out: &mut Vec<String>) {
    let at = p.join("/");
    if in_tl && has_key(v, "clock", name_map(key, v)) {
        out.push(format!("{at}: clock: inside a timeline, whose lanes have a planned clock (`now`) and measured groups (V46)"));
        return;
    }
    let Some(what) = read_in(v, timed, name_map(key, v)) else { return };
    if !matches!((kind, key), ("let", "value") | ("emit", "value")) {
        out.push(format!("{at}: reads the clock (`{what}`): a clock's value reaches only an `emit` (V46)"));
        return;
    }
    if let Some(bad) = combined(v, timed) {
        out.push(format!("{at}: `{bad}` of a clock's value: a clock's values are only added and subtracted (V46)"));
        return;
    }
    if kind == "emit" {
        let name = a.get("name").and_then(|n| n.as_str()).unwrap_or("");
        let up = p[..p.len() - 1].join("/");
        match degree(v, timed) {
            0 => {}
            1 if matches!(a.get("reduce").and_then(|r| r.as_str()), Some("min" | "max")) => {}
            1 => out.push(format!("{up}: emit `{name}`: an instant is reduced by `min` or `max` (V46)")),
            d => out.push(format!("{up}: emit `{name}`: {d} clock readings, net; an emit's value is a duration (0) or an instant (1) (V46)")),
        }
    }
}

/// The typed tree's degree of `e` (as `degree`), and whether it reads the clock at all.
fn typed(e: &Expr, timed: &HashMap<String, i64>) -> (i64, bool) {
    let Expr::Node(n) = e else { return (0, false) };
    let two = |x: &[Expr; 2]| (typed(&x[0], timed), typed(&x[1], timed));
    match n.as_ref() {
        ExprNode::Clock(_) => (1, true),
        ExprNode::Ref(name) | ExprNode::At { name, .. } => timed.get(name).map_or((0, false), |&d| (d, true)),
        ExprNode::Add(x) => {
            let ((a, r), (b, s)) = two(x);
            (a + b, r || s)
        }
        ExprNode::Sub(x) => {
            let ((a, r), (b, s)) = two(x);
            (a - b, r || s)
        }
        ExprNode::Neg(x) => {
            let (a, r) = typed(x, timed);
            (-a, r)
        }
        _ => (0, false),
    }
}

/// Marks each `emit` timed (its value reads the clock) and an instant (its readings net one),
/// from the document's clock names. Run by `ast::parse`; an emit is never in a timeline (V46).
pub fn annotate(ast: &mut Ast, timed: &HashMap<String, i64>) {
    fn walk(nodes: &mut [Node], timed: &HashMap<String, i64>) {
        for n in nodes {
            match n {
                Node::Emit { value, instant, timed: t, .. } => {
                    let (d, r) = typed(value, timed);
                    *instant = d == 1;
                    *t = r;
                }
                Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Group { body, .. }
                | Node::Span { body, .. } | Node::Submit { body, .. } | Node::Answered { body, .. } => walk(body, timed),
                Node::Cond { then, otherwise, .. } => {
                    walk(then, timed);
                    if let Some(b) = otherwise {
                        walk(b, timed);
                    }
                }
                Node::Answer { then, otherwise, .. } => {
                    walk(then, timed);
                    walk(otherwise, timed);
                }
                _ => {}
            }
        }
    }
    for a in ast.actors.values_mut() {
        walk(&mut a.body, timed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The run's wall clock is one reading of the wall clock advanced by the monotonic clock: two
    /// readings differ by exactly the monotonic time between them, so a step of the host's wall
    /// clock (WSL2's, 1 to 2 s back every 30 to 45 s) never reaches a run's times; and it starts
    /// at the wall clock.
    #[test]
    fn the_runs_wall_clock_is_the_wall_clock_read_once_then_monotonic() {
        let a = std::time::Instant::now();
        let b = a + std::time::Duration::from_millis(1500);
        assert_eq!(wall_ns_at(b) - wall_ns_at(a), 1_500_000_000);
        assert_eq!(wall_ns_at(a) - wall_ns_at(b), -1_500_000_000);
        let sys = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
        assert!((wall_s() - sys).abs() < 5.0, "{} against {sys}", wall_s());
        assert!(wall_ns() <= wall_ns() && (wall_ns() as f64 / 1e9 - wall_s()).abs() < 1.0);
        // the gate's times and the coordinator's offsets read this clock
        assert_eq!(crate::gate::wall_ns(a), wall_ns_at(a));
    }
    use serde_json::json;

    #[test]
    fn an_instant_is_put_on_rank_0_s_clock_and_a_duration_is_not() {
        let mut a = Emitted::new(Reduce::Min, true);
        a.add(1_000);
        a.add(900);
        a.seal(1);
        let mut b = Emitted::new(Reduce::Min, true);
        b.add(950);
        b.seal(0);
        b.merge(&a);
        // rank 1's clock runs 200 ns ahead of rank 0's: its 900 is rank 0's 700
        let offs = BTreeMap::from([(1, 200)]);
        assert_eq!(b.results(&offs), vec![("", 700.0), ("raw", 900.0)]);
        let mut d = Emitted::new(Reduce::Hist, false);
        for v in [10, 20, 30, -5] {
            d.add(v);
        }
        let r: BTreeMap<_, _> = d.results(&offs).into_iter().collect();
        assert_eq!((r["count"], r["max"]), (4.0, 30.0));
        let mut s = Emitted::new(Reduce::Sum, false);
        assert!(s.results(&offs).is_empty());
        s.add(3);
        s.merge(&Emitted { n: 1, min: 4, max: 4, sum: 4, ..Emitted::new(Reduce::Sum, false) });
        assert_eq!(s.results(&offs), vec![("", 7.0)]);
        let mut m = Emitted::new(Reduce::Max, true);
        m.add(5);
        m.seal(1);
        assert_eq!(m.results(&offs), vec![("", -195.0), ("raw", 5.0)]);
        assert_eq!(Emitted { n: 1, min: 2, max: 2, ..Emitted::new(Reduce::Max, false) }.results(&offs), vec![("", 2.0)]);
        assert_eq!(Emitted { n: 1, min: 2, max: 2, ..Emitted::new(Reduce::Min, false) }.results(&offs), vec![("", 2.0)]);
    }

    /// The greatest of two hosts' values is the greater, whichever is merged into which, and of one
    /// rank's two seals the wider span.
    #[test]
    fn a_merged_emit_is_of_both_hosts_values() {
        let one = |v: i64, rank: i64, instant: bool| {
            let mut e = Emitted::new(Reduce::Max, instant);
            e.add(v);
            e.seal(rank);
            e
        };
        for (x, y) in [(5, 9), (9, 5)] {
            let mut a = one(x, 0, false);
            a.merge(&one(y, 1, false));
            assert_eq!((a.n, a.max, a.min, a.results(&BTreeMap::new())), (2, 9, 5, vec![("", 9.0)]));
            assert!(a.by_rank.is_empty(), "a duration is on no rank's clock");
            let mut a = one(x, 1, true);
            a.merge(&one(y, 1, true));
            assert_eq!(a.by_rank, BTreeMap::from([(1, (5, 9))]));
        }
        let mut none = Emitted::new(Reduce::Max, true);
        none.seal(3);
        assert!(none.by_rank.is_empty(), "a rank that emitted nothing");
    }

    #[test]
    fn a_phase_s_marks_span_every_rank_on_rank_0_s_clock() {
        let mut m = Marks::default();
        assert_eq!(m.span(&BTreeMap::new()), None);
        m.add(100, 500);
        assert_eq!(m.span(&BTreeMap::new()), Some((100, 500)));
        m.seal(0);
        let mut o = Marks::default();
        o.add(150, 700);
        o.seal(1);
        m.merge(&o);
        // rank 1's (150, 700) on rank 0's clock is (50, 600)
        assert_eq!(m.span(&BTreeMap::from([(1, 100)])), Some((50, 600)));
    }

    #[test]
    fn a_clock_s_names_and_their_readings_net() {
        let actors = json!({"a": {"body": [
            {"let": {"name": "t0", "value": {"clock": {}}}},
            {"let": {"name": "d", "value": {"sub": [{"clock": {}}, {"ref": "t0"}]}}},
            {"let": {"name": "n", "value": 3}},
            {"let": {"name": "e", "value": {"add": [{"ref": "d"}, {"ref": "n"}]}}}]}});
        let t = names(&actors);
        assert_eq!(t.get("t0"), Some(&1));
        assert_eq!(t.get("d"), Some(&0));
        assert_eq!(t.get("e"), Some(&0));
        assert_eq!(t.get("n"), None);
        assert_eq!(degree(&json!({"neg": {"ref": "t0"}}), &t), -1);
        assert_eq!(degree(&json!({"at": {"ref": "t0", "index": 0}}), &t), 1);
        assert_eq!(read(&json!({"at": {"ref": "t0", "index": 0}}), &t).as_deref(), Some("t0"));
        assert_eq!(combined(&json!({"max": [{"ref": "t0"}, 1]}), &t).as_deref(), Some("max"));
        assert_eq!(combined(&json!({"sub": [{"ref": "t0"}, 1]}), &t), None);
    }
}

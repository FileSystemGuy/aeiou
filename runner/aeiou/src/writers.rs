//! Whose writes an `as_written` object holds, read off the document (rule V4; RC4, 2026-12-30).
//! A walk knows its own writes and no other's, so the end of its furthest one is the object's
//! size unless another instance or another lane writes the object too, further: ior-hard's one
//! file, on several hosts read past the reader's own last block. For one object, by its fields,
//! each write of its namespace is asked whether another walk issues it to that object, and where
//! the furthest such write ends, by the ranges of the instances and the indices around it. What
//! is not shown to be another's write to the same object changes nothing: the walk's own end
//! stands. The answer is the document's, at its parameters and `replicas`, on any number of hosts.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::ast::{any_node, each_child, ActorAttr, Expr, ExprLike, ExprNode, FallocFlag, Handle, Literal, Node, OpenFlag, PValue, Repeat, Whence};
use crate::eval::{Model, Params, Value};

/// What the document shows other walks to write of one object, a write each; none where the end
/// of the walk's own furthest write is the object's. Cloned with its file's state at every op, so
/// the common one is held in place.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Others {
    #[default]
    None,
    One(Wrote),
    Many(Arc<[Wrote]>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wrote {
    /// Where the furthest ends; `None` where every instance writes, to ends that differ and are
    /// not known.
    to: Option<i64>,
    /// What it does not come before: in another actor, the global barriers alone.
    from: Place,
    mine: bool,
}

/// Where a statement stands: in the document (for a write, where the outermost loop around it
/// does), and the global barriers its actor has passed, where the document gives their count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    at: usize,
    barriers: Option<usize>,
}

impl Place {
    /// After every statement.
    pub const END: Place = Place { at: usize::MAX, barriers: None };
}

impl Others {
    /// The object's size at the statement `at` gives the place of (`Writers::at`), for a walk
    /// whose own furthest write ends at `own`: what the others write in statements still to come
    /// is not in it. `None` where it is not known.
    pub fn size(&self, own: i64, at: impl Fn() -> Place) -> Option<i64> {
        let all = match self {
            Others::None => return Some(own),
            Others::One(w) => std::slice::from_ref(w),
            Others::Many(v) => v,
        };
        if all.iter().all(|w| w.to.is_some_and(|n| n <= own)) {
            return Some(own);
        }
        let at = at();
        let past = |w: &&Wrote| if w.mine { w.from.at <= at.at } else { w.from.barriers.zip(at.barriers).is_none_or(|(w, r)| w <= r) };
        all.iter().filter(past).try_fold(own, |n, w| Some(n.max(w.to?)))
    }
}

/// The walks an object may be shared by: an actor's instances, or a fork's lanes by its index.
#[derive(Clone, Copy, PartialEq)]
enum Axis<'a> {
    Actor,
    Lane(&'a str),
}

/// What tells the walks of an axis apart at a write: the field that does, or the one a condition
/// lets through; each as text, two writes agreeing when it is one.
#[derive(PartialEq)]
enum By {
    Name(String),
    Guard(String),
}

/// Where a write is: at an offset it states whatever the open (a truncate, a fallocate), at one
/// that holds but on an `APPEND` open, whose writes go to the end (a `write`'s own, or the one the
/// statement just before it gives: an `lseek` from `SET`, or the file's `open`, its start), or at
/// the file's position.
#[derive(Clone, Copy, PartialEq)]
enum At {
    Stated,
    Sought,
    Position,
}

/// What stands around a statement: a loop or a fork, its index `from + step × k` below the end
/// (a `parallel`'s and a `loader`'s end a width), or a condition and whether it holds.
#[derive(Clone, Copy)]
enum Around<'a> {
    Index { name: &'a str, from: Option<&'a Expr>, to: &'a Expr, step: Option<&'a Expr>, width: bool },
    If(&'a Expr, bool),
}

/// A write's length, offset, and count.
type Extent<'a> = [Option<&'a Expr>; 3];

struct Site<'a> {
    actor: &'a str,
    ns: &'a str,
    fields: &'a BTreeMap<String, Expr>,
    around: Vec<Around<'a>>,
    lanes: Vec<&'a str>,
    stands: Place,
    /// What says where it ends, for a write, whose end is a function of them.
    extent: Option<Extent<'a>>,
    /// By the axes around the write, the actor's first; `None` where nothing does.
    by: Vec<Option<By>>,
    /// Issued by a body the walk that reads never sees the writes of (a worker's, an eviction's).
    apart: bool,
    /// The same objects in every instance, and under the same conditions.
    common: bool,
    /// Every instance writes to the same end, as far as the statement itself says.
    alike: bool,
    at: At,
    /// The namespaces a rename's source may be in: its extent is the target's.
    from: Vec<&'a str>,
}

/// Bindings followed through one another at most this far (V1 refuses one made of itself).
const DEPTH: usize = 64;

struct Scan<'a> {
    actor: &'a str,
    lets: HashMap<&'a str, &'a ExprLike>,
    lanes: Vec<&'a str>,
    conds: Vec<(&'a Expr, bool)>,
    around: Vec<Around<'a>>,
    /// Each statement's place in the document, by its address.
    places: crate::fasthash::HashMap<usize, Place>,
    /// The place of the outermost loop around the statement.
    outer: Option<Place>,
    barriers: Option<usize>,
    apart: bool,
    sites: Vec<Site<'a>>,
    /// The namespaces whose files' positions may differ between instances, or that are appended to.
    adrift: Vec<&'a str>,
    appended: Vec<&'a str>,
}

/// Every write to an `as_written` namespace, by namespace; of a model being built, none.
#[derive(Default)]
pub struct Writers<'a> {
    /// A namespace's sites; none where each of its objects has one writer, or all write it alike.
    sites: Vec<Vec<Site<'a>>>,
    /// Whether each writes to the same end whichever instance issues it, all told.
    alike: Vec<Vec<bool>>,
    /// The namespaces a file of which is opened to append: no position but its end.
    appended: Vec<&'a str>,
    /// The place of each statement, by its address.
    places: crate::fasthash::HashMap<usize, Place>,
    lets: HashMap<&'a str, HashMap<&'a str, &'a ExprLike>>,
    counts: HashMap<&'a str, i64>,
    params: Option<&'a Params>,
}

/// The writes of a model's document (`build_model`, the rest of the model made).
pub fn of<'a>(model: &Model<'a>) -> Writers<'a> {
    if model.namespaces.iter().all(|ns| ns.size.is_some()) {
        return Writers::default();
    }
    // a count that does not evaluate is refused where the walk begins; here, more than one
    let counted: Vec<(String, i64)> = crate::vm::actor_counts(model).unwrap_or_default().into_iter().map(|(k, n)| (k.to_string(), n)).collect();
    let ast = model.ast;
    let mut counts: HashMap<&'a str, i64> = HashMap::new();
    let (mut lets, mut places) = (HashMap::new(), crate::fasthash::HashMap::default());
    let (mut sites, mut adrift, mut appended) = (Vec::new(), Vec::new(), Vec::new());
    for (name, a) in &ast.actors {
        counts.extend(counted.iter().find(|(k, _)| k == name).map(|(_, n)| (name.as_str(), *n)));
        let mut s = Scan { actor: name, lets: HashMap::new(), lanes: vec![], conds: vec![], around: vec![], places, outer: None, barriers: Some(0), apart: false, sites, adrift, appended };
        s.bind(&a.body);
        s.body(&a.body);
        (sites, adrift, appended, places) = (s.sites, s.adrift, s.appended, s.places);
        lets.insert(name.as_str(), s.lets);
    }
    let one = |s: &Site<'_>| alike_at(s, &sites, &adrift, &appended, 0);
    let by_ns: Vec<Vec<bool>> = model.namespaces.iter().map(|ns| sites.iter().filter(|s| s.ns == ns.name).map(one).collect()).collect();
    let mut out: Vec<Vec<Site<'a>>> = model.namespaces.iter().map(|_| Vec::new()).collect();
    for s in sites {
        if let Some(i) = model.namespaces.iter().position(|ns| ns.name == s.ns) {
            out[i].push(s);
        }
    }
    for (v, alike) in out.iter_mut().zip(&by_ns) {
        if one_writer(v, &counts, alike.iter().all(|a| *a)) {
            v.clear();
        }
    }
    Writers { sites: out, alike: by_ns, appended, places, lets, counts, params: Some(model.params) }
}

/// Whether every instance that issues `s` writes to one end.
fn alike_at(s: &Site<'_>, sites: &[Site<'_>], adrift: &[&str], appended: &[&str], depth: usize) -> bool {
    let held = match s.at {
        At::Stated => true,
        At::Sought => !appended.contains(&s.ns),
        At::Position => !adrift.contains(&s.ns),
    };
    depth < DEPTH && s.alike && held && s.from.iter().all(|f| sites.iter().filter(|x| x.ns == *f).all(|x| alike_at(x, sites, adrift, appended, depth + 1)))
}

/// Whether each object of a namespace of these sites has one writer, told apart by one field or
/// one condition at every site, or is written alike by every instance.
fn one_writer(sites: &[Site<'_>], counts: &HashMap<&str, i64>, alike: bool) -> bool {
    let Some(first) = sites.first() else { return true };
    let many = |s: &Site| counts.get(s.actor).is_none_or(|n| *n > 1);
    let same = alike && sites.iter().all(|s| s.common);
    sites.iter().all(|s| {
        s.actor == first.actor && !s.apart && s.by.len() == first.by.len()
            && s.by.iter().zip(&first.by).enumerate().all(|(axis, (b, f))| (axis == 0 && (same || !many(s))) || (b.is_some() && b == f))
    })
}

/// The index an actor's instances are told by, among the names of its lanes and loops.
const ID: &str = "";

/// Whether a write goes to an object, for some of the walks that issue it.
#[derive(Clone, Copy, PartialEq)]
enum Same {
    Yes,
    /// Not shown.
    Open,
    Never,
}

/// The values an index takes: the first, the last, and the step between two.
#[derive(Clone, Copy, PartialEq)]
struct Span {
    lo: i64,
    hi: i64,
    step: i64,
}

impl Span {
    /// Those of these from `lo` to `hi`; none left makes `lo > hi`.
    fn within(self, lo: i64, hi: i64) -> Option<Span> {
        let up = |x: i64| x.checked_sub(self.lo)?.checked_add(self.step - 1)?.div_euclid(self.step).checked_mul(self.step)?.checked_add(self.lo);
        let lo = if lo <= self.lo { self.lo } else { up(lo)? };
        let hi = if hi >= self.hi { self.hi } else { self.lo.checked_add((hi.checked_sub(self.lo)?).div_euclid(self.step).checked_mul(self.step)?)? };
        Some(Span { lo, hi, step: if lo == hi { 1 } else { self.step } })
    }

    /// Those of these that are also of `s`; `None` where they are not one span.
    fn and(self, s: Span) -> Option<Span> {
        if s.step == 1 || (s.step == self.step && s.lo.checked_sub(self.lo)? % s.step == 0) {
            self.within(s.lo, s.hi)
        } else if self.step == 1 {
            s.within(self.lo, self.hi)
        } else {
            None
        }
    }
}

/// The walks that may issue a site's write: the ranges of the instances and the indices around
/// it, narrowed by the object's name and the conditions.
struct Walks<'w, 'a> {
    w: &'w Writers<'a>,
    s: &'w Site<'a>,
    narrowed: Vec<(&'a str, Span)>,
}

impl<'a> Writers<'a> {
    /// What walks other than instance `me` of `actor` write of the object of namespace `ns` with
    /// the field values `value` gives.
    pub fn others<'v>(&self, ns: usize, actor: &str, me: i64, value: &dyn Fn(&str) -> Option<&'v Value<'a>>) -> Others where 'a: 'v {
        let Some(sites) = self.sites.get(ns).filter(|s| !s.is_empty()) else { return Others::default() };
        let found: Vec<(usize, Walks, Same)> = sites.iter().enumerate().map(|(i, s)| {
            let mut x = Walks { w: self, s, narrowed: Vec::new() };
            let same = x.meet(value);
            (i, x, same)
        }).filter(|f| f.2 != Same::Never).collect();
        let mut wrote = Vec::new();
        for (i, x, same) in &found {
            let (s, alike) = (x.s, self.alike[ns][*i]);
            // a write every instance issues, alone in what may name the object, is what named it
            if *same != Same::Yes && !(s.common && found.len() == 1) {
                continue;
            }
            let here = s.actor == actor && !s.apart;
            if here && x.point(ID) == Some(me) && s.lanes.iter().all(|l| x.point(l).is_some()) {
                continue; // this walk's own
            }
            if here && s.common && alike && s.lanes.is_empty() {
                continue; // what the others write is what this walk does, as it does it
            }
            let ends = *same == Same::Yes && !(s.at == At::Sought && self.appended.contains(&s.ns));
            let to = x.end().filter(|_| ends);
            if to.is_some() || (!alike && s.common && self.counts.get(s.actor).is_none_or(|n| *n > 1)) {
                wrote.push(Wrote { to, from: s.stands, mine: s.actor == actor });
            }
        }
        match wrote[..] {
            [] => Others::None,
            [w] => Others::One(w),
            _ => Others::Many(wrote.into()),
        }
    }

    /// The place of the statement `n` in the document.
    pub fn at(&self, n: &Node) -> Place {
        self.places.get(&(n as *const Node as usize)).copied().unwrap_or(Place::END)
    }
}

impl<'a> Walks<'_, 'a> {
    /// Narrows the walks to those that write the object, each field and each condition in turn
    /// until none says more.
    fn meet<'v>(&mut self, value: &dyn Fn(&str) -> Option<&'v Value<'a>>) -> Same where 'a: 'v {
        loop {
            let before = self.narrowed.clone();
            let mut same = Same::Yes;
            for (f, e) in self.s.fields {
                match value(f).map_or(Same::Open, |v| self.named(e, v)) {
                    Same::Never => return Same::Never,
                    Same::Open => same = Same::Open,
                    Same::Yes => {}
                }
            }
            for a in &self.s.around {
                let holds = match a {
                    Around::If(t, yes) => self.holds(t, *yes, 0),
                    Around::Index { name, .. } => match self.range(name) {
                        Some((lo, hi)) if lo > hi => Same::Never,
                        Some(_) => Same::Yes,
                        None => Same::Open,
                    },
                };
                match holds {
                    Same::Never => return Same::Never,
                    Same::Open => same = Same::Open,
                    Same::Yes => {}
                }
            }
            if self.range(ID).is_some_and(|(lo, hi)| lo > hi) {
                return Same::Never;
            }
            if self.narrowed == before {
                return same;
            }
        }
    }

    /// `e`, through the bindings it is one of.
    fn bare(&self, mut e: &'a Expr) -> &'a Expr {
        for _ in 0..DEPTH {
            let Expr::Node(n) = e else { break };
            let ExprNode::Ref(name) = n.as_ref() else { break };
            match self.w.lets[self.s.actor].get(name.as_str()) {
                Some(ExprLike::Expr(b)) => e = b,
                _ => break,
            }
        }
        e
    }

    /// The instances' or an index's name, where `e` is one alone.
    fn index(&self, e: &'a Expr) -> Option<&'a str> {
        match self.bare(e) {
            Expr::Node(n) => match n.as_ref() {
                ExprNode::Actor(ActorAttr::Id) => Some(ID),
                ExprNode::Index(name) => Some(name),
                _ => None,
            },
            _ => None,
        }
    }

    fn literal(&self, e: &'a Expr) -> Option<&'a Literal> {
        match self.bare(e) {
            Expr::Lit(l) => Some(l),
            Expr::Node(n) => match n.as_ref() {
                ExprNode::Param(p) => match self.w.params?.values.get(p) {
                    Some(PValue::Scalar(l)) => Some(l),
                    _ => None,
                },
                _ => None,
            },
        }
    }

    /// Whether the field `e` has the value `v`.
    fn named(&mut self, e: &'a Expr, v: &Value<'a>) -> Same {
        match v {
            Value::Str(v) => match self.literal(e) {
                Some(Literal::Str(s)) if s.as_str() == &**v => Same::Yes,
                Some(Literal::Str(_)) => Same::Never,
                _ => Same::Open,
            },
            Value::Int(v) => match self.eval(e, 0) {
                Some((lo, hi)) if *v < lo || *v > hi => Same::Never,
                Some((lo, hi)) if lo == hi => Same::Yes,
                _ => self.narrow(e, Span { lo: *v, hi: *v, step: 1 }, 0),
            },
            _ => Same::Open,
        }
    }

    /// The walks left narrowed to those for which `e` is one of `to`: of an index, and of a sum,
    /// a product, a quotient, or a remainder of one with a value all the walks share.
    fn narrow(&mut self, e: &'a Expr, to: Span, depth: usize) -> Same {
        if let Some(name) = self.index(e) {
            let Some(was) = self.span(name) else { return Same::Open };
            let Some(now) = was.and(to) else { return Same::Open };
            if now.lo > now.hi {
                return Same::Never;
            }
            if now != was {
                self.narrowed.retain(|n| n.0 != name);
                self.narrowed.push((name, now));
            }
            return Same::Yes;
        }
        let Expr::Node(n) = self.bare(e) else { return Same::Open };
        if depth >= DEPTH {
            return Same::Open;
        }
        let (whole, one) = (to.step == 1, to.lo == to.hi);
        let next = match n.as_ref() {
            ExprNode::Add([a, b]) => match (self.value(a), self.value(b)) {
                (_, Some(c)) => to.lo.checked_sub(c).zip(to.hi.checked_sub(c)).map(|(lo, hi)| (a, Span { lo, hi, ..to })),
                (Some(c), _) => to.lo.checked_sub(c).zip(to.hi.checked_sub(c)).map(|(lo, hi)| (b, Span { lo, hi, ..to })),
                _ => None,
            },
            ExprNode::Sub([a, b]) => self.value(b).and_then(|c| Some((a, Span { lo: to.lo.checked_add(c)?, hi: to.hi.checked_add(c)?, ..to }))),
            ExprNode::Mul([a, b]) if whole => match (self.value(a), self.value(b)) {
                (_, Some(c)) if c > 0 => Some((a, c)),
                (Some(c), _) if c > 0 => Some((b, c)),
                _ => None,
            }.map(|(x, c)| (x, Span { lo: to.lo.div_euclid(c) + (to.lo.rem_euclid(c) != 0) as i64, hi: to.hi.div_euclid(c), step: 1 })),
            ExprNode::Div([a, b]) if whole => self.value(b).filter(|c| *c > 0).and_then(|c| Some((a, Span { lo: to.lo.checked_mul(c)?, hi: to.hi.checked_mul(c)?.checked_add(c - 1)?, step: 1 }))),
            ExprNode::Mod([a, b]) if one => self.value(b).filter(|c| *c > 0).zip(self.eval(a, 0)).and_then(|(c, (lo, hi))| {
                if !(0..c).contains(&to.lo) {
                    return Some((a, Span { lo: 0, hi: -1, step: 1 }));
                }
                let lo = lo.checked_add((to.lo - lo).rem_euclid(c))?;
                Some((a, Span { lo, hi: lo.checked_add(hi.checked_sub(lo)?.div_euclid(c).checked_mul(c)?)?, step: c }))
            }),
            _ => None,
        };
        match next {
            Some((_, to)) if to.lo > to.hi => Same::Never,
            Some((x, to)) => self.narrow(x, to, depth + 1),
            None => Same::Open,
        }
    }

    #[allow(clippy::type_complexity)]
    fn around(&self, name: &str) -> Option<(Option<&'a Expr>, &'a Expr, Option<&'a Expr>, bool)> {
        self.s.around.iter().find_map(|a| match a {
            Around::Index { name: n, from, to, step, width } if *n == name => Some((*from, *to, *step, *width)),
            _ => None,
        })
    }

    /// The values of the instances or of an index; `None` where they are not the same for every
    /// walk left.
    fn span(&self, name: &str) -> Option<Span> {
        if let Some((_, s)) = self.narrowed.iter().find(|n| n.0 == name) {
            return Some(*s);
        }
        if name == ID {
            return Some(Span { lo: 0, hi: self.w.counts.get(self.s.actor)?.checked_sub(1)?, step: 1 });
        }
        let (from, to, step, width) = self.around(name)?;
        let or = |e: Option<&'a Expr>, n: i64| e.map_or(Some(n), |e| self.value(e));
        let (lo, to, step) = (or(from, 0)?, self.value(to)?, or(step, 1)?);
        if step < 1 {
            return None;
        }
        let n = if width { to } else { to.checked_sub(lo)?.checked_add(step - 1)?.div_euclid(step) };
        Some(Span { lo, hi: lo.checked_add((n.max(0) - 1).checked_mul(step)?)?, step })
    }

    fn range(&self, name: &str) -> Option<(i64, i64)> {
        self.span(name).map(|s| (s.lo, s.hi))
    }

    fn point(&self, name: &str) -> Option<i64> {
        self.range(name).filter(|(lo, hi)| lo == hi).map(|r| r.0)
    }

    /// `e`, where every walk left gives it one value.
    fn value(&self, e: &'a Expr) -> Option<i64> {
        self.eval(e, 0).filter(|(lo, hi)| lo == hi).map(|r| r.0)
    }

    /// The least and the greatest value of `e` over the walks left, each reached where it grows
    /// with an index at every place it reads it, or falls at every one (`read`).
    fn eval(&self, e: &'a Expr, depth: usize) -> Option<(i64, i64)> {
        if let Some(l) = self.literal(e) {
            return if let Literal::Int(n) = l { Some((*n, *n)) } else { None };
        }
        if depth >= DEPTH {
            return None;
        }
        let Expr::Node(n) = self.bare(e) else { return None };
        let two = |a: &'a [Expr; 2]| Some((self.eval(&a[0], depth + 1)?, self.eval(&a[1], depth + 1)?));
        match n.as_ref() {
            ExprNode::Param(p) => self.w.params?.scale.get(p).map(|n| (n, n)),
            ExprNode::Actor(ActorAttr::Id) => self.range(ID),
            ExprNode::Actor(ActorAttr::Count) => self.w.counts.get(self.s.actor).map(|n| (*n, *n)),
            ExprNode::Index(name) => self.range(name),
            ExprNode::Add(a) => two(a).and_then(|(x, y)| Some((x.0.checked_add(y.0)?, x.1.checked_add(y.1)?))),
            ExprNode::Sub(a) => two(a).and_then(|(x, y)| Some((x.0.checked_sub(y.1)?, x.1.checked_sub(y.0)?))),
            ExprNode::Neg(x) => self.eval(x, depth + 1).and_then(|x| Some((x.1.checked_neg()?, x.0.checked_neg()?))),
            ExprNode::Mul(a) => two(a).filter(|(x, y)| x.0 >= 0 && y.0 >= 0).and_then(|(x, y)| Some((x.0.checked_mul(y.0)?, x.1.checked_mul(y.1)?))),
            ExprNode::Div(a) => two(a).filter(|(x, y)| x.0 >= 0 && y.0 == y.1 && y.0 > 0).map(|(x, y)| (x.0 / y.0, x.1 / y.0)),
            ExprNode::CeilDiv(a) => two(a).filter(|(x, y)| x.0 >= 0 && y.0 == y.1 && y.0 > 0).map(|(x, y)| (x.0 / y.0 + (x.0 % y.0 != 0) as i64, x.1 / y.0 + (x.1 % y.0 != 0) as i64)),
            // of values that stay between two multiples
            ExprNode::Mod(a) => two(a).filter(|(x, y)| x.0 >= 0 && y.0 == y.1 && y.0 > 0 && x.0 / y.0 == x.1 / y.0).map(|(x, y)| (x.0 % y.0, x.1 % y.0)),
            ExprNode::Min(a) => two(a).map(|(x, y)| (x.0.min(y.0), x.1.min(y.1))),
            ExprNode::Max(a) => two(a).map(|(x, y)| (x.0.max(y.0), x.1.max(y.1))),
            _ => None,
        }
    }

    /// The indices `e` reads that are not one value, each time with whether `e` grows with it.
    fn read(&self, e: &'a Expr, grows: bool, out: &mut Vec<(&'a str, bool)>, depth: usize) {
        if let Some(name) = self.index(e) {
            if self.point(name).is_none() {
                out.push((name, grows));
            }
            return;
        }
        let Expr::Node(n) = self.bare(e) else { return };
        if depth >= DEPTH {
            return;
        }
        match n.as_ref() {
            ExprNode::Neg(x) => self.read(x, !grows, out, depth + 1),
            ExprNode::Sub([a, b]) => {
                self.read(a, grows, out, depth + 1);
                self.read(b, !grows, out, depth + 1);
            }
            _ => each_child(self.bare(e), &mut |c| self.read(c, grows, out, depth + 1)),
        }
    }

    /// The furthest end of the write over the walks left; `None` where it is not known.
    fn end(&self) -> Option<i64> {
        let [len, offset, repeat] = self.s.extent?;
        let mut read = Vec::new();
        [len, offset, repeat].into_iter().flatten().for_each(|e| self.read(e, true, &mut read, 0));
        read.sort_unstable();
        if read.windows(2).any(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1) {
            return None;
        }
        let of = |e: Option<&'a Expr>, n: i64| e.map_or(Some(n), |e| self.eval(e, 0).filter(|r| r.0 >= 0).map(|r| r.1));
        let (len, offset, repeat) = (of(len, 0)?, of(offset, 0)?, of(repeat, 1)?);
        match len.checked_mul(repeat)? {
            0 => Some(0),
            n => offset.checked_add(n),
        }
    }

    /// Whether the condition `t` comes out `yes`, the walks narrowed to those it does for.
    fn holds(&mut self, t: &'a Expr, yes: bool, depth: usize) -> Same {
        if let Some(Literal::Bool(b)) = self.literal(t) {
            return if *b == yes { Same::Yes } else { Same::Never };
        }
        let Expr::Node(n) = self.bare(t) else { return Same::Open };
        if depth >= DEPTH {
            return Same::Open;
        }
        match n.as_ref() {
            ExprNode::Not(x) => self.holds(x, !yes, depth + 1),
            ExprNode::And(v) if yes => self.all(v, yes, depth),
            ExprNode::Or(v) if !yes => self.all(v, yes, depth),
            ExprNode::Eq([a, b]) => self.equal(a, b, yes),
            ExprNode::Ne([a, b]) => self.equal(a, b, !yes),
            ExprNode::Lt([a, b]) => if yes { self.less(a, b, 1) } else { self.less(b, a, 0) },
            ExprNode::Le([a, b]) => if yes { self.less(a, b, 0) } else { self.less(b, a, 1) },
            ExprNode::Gt([a, b]) => if yes { self.less(b, a, 1) } else { self.less(a, b, 0) },
            ExprNode::Ge([a, b]) => if yes { self.less(b, a, 0) } else { self.less(a, b, 1) },
            _ => Same::Open,
        }
    }

    fn all(&mut self, v: &'a [Expr], yes: bool, depth: usize) -> Same {
        let mut same = Same::Yes;
        for t in v {
            match self.holds(t, yes, depth + 1) {
                Same::Never => return Same::Never,
                Same::Open => same = Same::Open,
                Same::Yes => {}
            }
        }
        same
    }

    /// `a + by <= b`.
    fn less(&mut self, a: &'a Expr, b: &'a Expr, by: i64) -> Same {
        let (Some(x), Some(y)) = (self.eval(a, 0), self.eval(b, 0)) else { return Same::Open };
        if x.1.saturating_add(by) <= y.0 {
            Same::Yes
        } else if x.0.saturating_add(by) > y.1 {
            Same::Never
        } else if y.0 == y.1 {
            self.narrow(a, Span { lo: x.0, hi: y.0.saturating_sub(by), step: 1 }, 0)
        } else if x.0 == x.1 {
            self.narrow(b, Span { lo: x.0.saturating_add(by), hi: y.1, step: 1 }, 0)
        } else {
            Same::Open
        }
    }

    fn equal(&mut self, a: &'a Expr, b: &'a Expr, yes: bool) -> Same {
        let (Some(x), Some(y)) = (self.eval(a, 0), self.eval(b, 0)) else { return Same::Open };
        if x.1 < y.0 || y.1 < x.0 {
            return if yes { Same::Never } else { Same::Yes };
        }
        if x.0 == x.1 && x == y {
            return if yes { Same::Yes } else { Same::Never };
        }
        for (e, r, v) in [(a, x, y), (b, y, x)] {
            if v.0 != v.1 {
                continue;
            }
            if yes {
                return self.narrow(e, Span { lo: v.0, hi: v.0, step: 1 }, 0);
            }
            // without one value: that of an index at an end of its span, or one between, which
            // leaves both ends
            if self.index(e).is_some() {
                return match v.0 {
                    v if v == r.0 => self.narrow(e, Span { lo: v + 1, hi: r.1, step: 1 }, 0),
                    v if v == r.1 => self.narrow(e, Span { lo: r.0, hi: v - 1, step: 1 }, 0),
                    _ => Same::Yes,
                };
            }
        }
        Same::Open
    }
}

impl<'a> Scan<'a> {
    fn bind(&mut self, nodes: &'a [Node]) {
        for n in nodes {
            if let Node::Let { name, value } = n {
                self.lets.insert(name, value);
            }
            each_body(n, &mut |b| self.bind(b));
        }
    }

    fn body(&mut self, nodes: &'a [Node]) {
        for (i, n) in nodes.iter().enumerate() {
            // one passed as often as a loop runs, or a condition holds, is not counted, nor is any
            // after it
            let global = |b: &[Node]| any_node(b, &|n| matches!(n, Node::Barrier { scope } if scope == "global"));
            if matches!(n, Node::Loop { .. } | Node::Cond { .. } | Node::Parallel { .. } | Node::Loader { .. }) && global(std::slice::from_ref(n)) {
                self.barriers = None;
            }
            let place = Place { at: self.places.len(), barriers: self.barriers };
            self.places.insert(n as *const Node as usize, place);
            let outer = self.outer;
            if matches!(n, Node::Loop { .. } | Node::Timeline { .. }) {
                self.outer = outer.or(Some(place));
            }
            match n {
                Node::Write { file, len, offset, repeat, .. } => {
                    let same = |f: &Handle| format!("{f:?}") == format!("{file:?}");
                    // the statement before says where its file's position is
                    let (at, from) = match i.checked_sub(1).map(|i| &nodes[i]) {
                        _ if offset.is_some() => (At::Sought, offset.as_ref()),
                        Some(Node::Lseek { file: f, offset, whence: Whence::SET }) if same(f) => (At::Sought, Some(offset)),
                        Some(Node::Open { file: f, .. }) if same(f) => (At::Sought, None),
                        _ => (At::Position, None),
                    };
                    self.write(file, [Some(len), from, repeat.as_ref()], at, true, vec![]);
                }
                Node::Truncate { file, len, .. } | Node::Ftruncate { file, len, .. } => self.write(file, [Some(len), None, None], At::Stated, false, vec![]),
                Node::Fallocate { file, offset, len, mode, .. } => self.write(file, [Some(len), offset.as_ref(), None], At::Stated, FallocFlag::mode(mode) == 0, vec![]),
                Node::Rename { from, to, .. } => {
                    let from = self.objects(from).into_iter().map(|o| o.0).collect();
                    self.write(to, [None; 3], At::Stated, false, from);
                }
                // what moves the position the next write is at
                Node::Lseek { file, offset, .. } => self.moves(file, &[offset]),
                Node::Read { file, len, offset: None, repeat, .. } => match repeat {
                    Some(Repeat::Count(n)) => self.moves(file, &[len, n]),
                    Some(Repeat::UntilEof(_)) => {}
                    None => self.moves(file, &[len]),
                },
                Node::Open { file, flags, .. } if flags.contains(&OpenFlag::APPEND) => {
                    let found = self.objects(file);
                    self.adrift.extend(found.iter().map(|o| o.0));
                    self.appended.extend(found.iter().map(|o| o.0));
                }
                Node::Parallel { index, body, .. } | Node::Loader { index, body, .. } => {
                    self.around.push(match n {
                        Node::Parallel { width, from, step, .. } => Around::Index { name: index, from: from.as_ref(), to: width, step: step.as_ref(), width: true },
                        Node::Loader { batches, .. } => Around::Index { name: index, from: None, to: batches, step: None, width: true },
                        _ => unreachable!(),
                    });
                    self.lanes.push(index);
                    self.body(body);
                    self.lanes.pop();
                    self.around.pop();
                }
                Node::Loop { index, from, to, step, body } => {
                    self.around.push(Around::Index { name: index, from: from.as_ref(), to, step: step.as_ref(), width: false });
                    // how often it runs is a condition of what it writes
                    let n = self.conds.len();
                    self.conds.extend([from.as_ref(), Some(to), step.as_ref()].into_iter().flatten().map(|e| (e, false)));
                    self.body(body);
                    self.conds.truncate(n);
                    self.around.pop();
                }
                Node::Cond { test, then, otherwise } => {
                    self.conds.push((test, true));
                    self.around.push(Around::If(test, true));
                    self.body(then);
                    self.around.pop();
                    self.conds.pop();
                    if let Some(o) = otherwise {
                        self.conds.push((test, false));
                        self.around.push(Around::If(test, false));
                        self.body(o);
                        self.around.pop();
                        self.conds.pop();
                    }
                }
                Node::Barrier { scope } if scope == "global" => self.barriers = self.barriers.map(|n| n + 1),
                Node::Submit { .. } | Node::Answered { .. } | Node::Answer { .. } => {
                    let was = std::mem::replace(&mut self.apart, true);
                    if let Node::Answer { op, .. } = n {
                        self.body(std::slice::from_ref(op));
                    }
                    each_body(n, &mut |b| self.body(b));
                    self.apart = was;
                }
                Node::Timeline { caches, body, .. } => {
                    self.body(body);
                    let was = std::mem::replace(&mut self.apart, true);
                    for o in caches.iter().filter_map(|c| c.on_evict.as_ref()) {
                        self.body(&o.body);
                    }
                    self.apart = was;
                }
                _ => each_body(n, &mut |b| self.body(b)),
            }
            self.outer = outer;
        }
    }

    /// A write through `h`: a site for each object it may name. `ends`: a write to the end its
    /// `extent` gives, where that names an offset.
    fn write(&mut self, h: &'a Handle, extent: Extent<'a>, at: At, ends: bool, from: Vec<&'a str>) {
        let found = self.objects(h);
        // one of several, by a condition: which is not shown
        let ends = ends && found.len() == 1;
        for (ns, fields) in found {
            let axes = std::iter::once(Axis::Actor).chain(self.lanes.iter().map(|l| Axis::Lane(l)));
            let by = axes
                .map(|x| {
                    let named = fields.iter().find(|(_, e)| self.tells(e, x, 0)).map(|(f, e)| By::Name(format!("{f}: {}", self.text(e))));
                    named.or_else(|| self.conds.iter().find_map(|(t, yes)| if *yes { self.lets_one(t, x) } else { None }))
                })
                .collect();
            let when = self.conds.iter().all(|c| self.same_for_all(c.0, 0));
            let common = when && fields.values().all(|e| self.same_for_all(e, 0));
            let alike = when && extent.into_iter().flatten().all(|e| self.same_for_all(e, 0));
            let known = (ends && at != At::Position).then_some(extent);
            self.sites.push(Site { actor: self.actor, ns, fields, around: self.around.clone(), lanes: self.lanes.clone(), stands: self.outer.unwrap_or(Place { at: self.places.len() - 1, barriers: self.barriers }), extent: known, by, apart: self.apart, common, alike, at, from: from.clone() });
        }
    }

    /// A statement that moves the position of `h`'s file by `by`.
    fn moves(&mut self, h: &'a Handle, by: &[&'a Expr]) {
        if !by.iter().copied().chain(self.conds.iter().map(|c| c.0)).all(|e| self.same_for_all(e, 0)) {
            let found = self.objects(h);
            self.adrift.extend(found.into_iter().map(|o| o.0));
        }
    }

    /// The objects `h` may name: each one's namespace and fields.
    fn objects(&self, h: &'a Handle) -> Vec<(&'a str, &'a BTreeMap<String, Expr>)> {
        let mut out = Vec::new();
        self.objects_of(h, 0, &mut out);
        out
    }

    fn objects_of(&self, h: &'a Handle, depth: usize, out: &mut Vec<(&'a str, &'a BTreeMap<String, Expr>)>) {
        match h {
            Handle::Ref(name) if depth < DEPTH => {
                if let Some(v) = self.lets.get(name.as_str()).copied() {
                    self.objects_in(v, depth + 1, out);
                }
            }
            Handle::Object { namespace, fields } => out.push((namespace, fields)),
            _ => {}
        }
    }

    fn objects_in(&self, v: &'a ExprLike, depth: usize, out: &mut Vec<(&'a str, &'a BTreeMap<String, Expr>)>) {
        match v {
            ExprLike::Handle(h) => self.objects_of(h, depth, out),
            ExprLike::Expr(Expr::Node(n)) => match n.as_ref() {
                ExprNode::Ref(name) | ExprNode::At { name, .. } | ExprNode::Prev { name, .. } if depth < DEPTH => {
                    if let Some(v) = self.lets.get(name.as_str()).copied() {
                        self.objects_in(v, depth + 1, out);
                    }
                }
                ExprNode::Cond(c) => {
                    self.objects_in(&c.then, depth, out);
                    self.objects_in(&c.otherwise, depth, out);
                }
                ExprNode::Table(t) => t.arms().for_each(|a| self.objects_in(a, depth, out)),
                _ => {}
            },
            _ => {}
        }
    }

    /// The expression a binding holds.
    fn bound(&self, name: &str) -> Option<&'a Expr> {
        match self.lets.get(name) {
            Some(ExprLike::Expr(e)) => Some(e),
            _ => None,
        }
    }

    /// `e` as text, a binding of it by what it is bound to.
    fn text(&self, e: &'a Expr) -> String {
        let mut e = e;
        for _ in 0..DEPTH {
            match e {
                Expr::Node(n) => match n.as_ref() {
                    ExprNode::Ref(name) => match self.bound(name) {
                        Some(b) => e = b,
                        None => break,
                    },
                    _ => break,
                },
                _ => break,
            }
        }
        format!("{e:?}")
    }

    /// Whether `e` moves with the axis's index, so that no two of its walks give one value: the
    /// index itself, a sum or a product it is in, and it modulo the instances. A quotient, a
    /// smaller modulus, a `min`, or a draw may give two walks one value.
    fn tells(&self, e: &'a Expr, axis: Axis<'a>, depth: usize) -> bool {
        let Expr::Node(n) = e else { return false };
        if depth >= DEPTH {
            return false;
        }
        match n.as_ref() {
            ExprNode::Actor(ActorAttr::Id) => axis == Axis::Actor,
            ExprNode::Index(name) => axis == Axis::Lane(name),
            ExprNode::Ref(name) | ExprNode::At { name, .. } => self.bound(name).is_some_and(|b| self.tells(b, axis, depth + 1)),
            ExprNode::Add(a) | ExprNode::Sub(a) | ExprNode::Mul(a) => a.iter().any(|x| self.tells(x, axis, depth + 1)),
            ExprNode::Neg(x) => self.tells(x, axis, depth + 1),
            ExprNode::Mod([x, m]) => {
                let all = matches!(m, Expr::Node(m) if matches!(m.as_ref(), ExprNode::Actor(ActorAttr::Count)) || matches!(m.as_ref(), ExprNode::Param(p) if p == "replicas" || p == "gpus"));
                axis == Axis::Actor && all && self.tells(x, axis, depth + 1)
            }
            ExprNode::Permute(p) => self.tells(&p.at, axis, depth + 1),
            _ => false,
        }
    }

    /// The one walk of an axis a condition holds for: `index = value`, or an `and` with one.
    fn lets_one(&self, test: &'a Expr, axis: Axis<'a>) -> Option<By> {
        let Expr::Node(n) = test else { return None };
        match n.as_ref() {
            ExprNode::Eq([a, b]) => [(a, b), (b, a)].into_iter().find(|(x, v)| self.tells(x, axis, 0) && self.same_for_all(v, 0)).map(|(x, v)| By::Guard(format!("{} = {}", self.text(x), self.text(v)))),
            ExprNode::And(v) => v.iter().find_map(|t| self.lets_one(t, axis)),
            _ => None,
        }
    }

    /// Whether every instance gives `e` one value: parameters, literals, loop indices, and
    /// arithmetic over them.
    fn same_for_all(&self, e: &'a Expr, depth: usize) -> bool {
        let Expr::Node(n) = e else { return true };
        if depth >= DEPTH {
            return false;
        }
        match n.as_ref() {
            ExprNode::Param(_) | ExprNode::Index(_) | ExprNode::Actor(ActorAttr::Count) | ExprNode::Count(_) | ExprNode::Dirs(_) => true,
            ExprNode::Ref(name) => self.bound(name).is_some_and(|b| self.same_for_all(b, depth + 1)),
            ExprNode::Add(_) | ExprNode::Sub(_) | ExprNode::Mul(_) | ExprNode::Div(_) | ExprNode::Mod(_) | ExprNode::CeilDiv(_) | ExprNode::Min(_) | ExprNode::Max(_)
            | ExprNode::Neg(_) | ExprNode::Eq(_) | ExprNode::Ne(_) | ExprNode::Lt(_) | ExprNode::Le(_) | ExprNode::Gt(_) | ExprNode::Ge(_) | ExprNode::And(_)
            | ExprNode::Or(_) | ExprNode::Not(_) | ExprNode::Cond(_) | ExprNode::Table(_) => {
                let mut all = true;
                each_child(e, &mut |c| all = all && self.same_for_all(c, depth + 1));
                all
            }
            _ => false,
        }
    }
}

/// The bodies directly in a statement, a cache's `on_evict` left to `Scan::body`.
fn each_body<'a>(n: &'a Node, f: &mut dyn FnMut(&'a [Node])) {
    match n {
        Node::Timeline { body, .. } | Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Group { body, .. }
        | Node::Submit { body, .. } | Node::Answered { body, .. } | Node::Span { body, .. } => f(body),
        Node::Cond { then, otherwise, .. } => {
            f(then);
            otherwise.iter().for_each(|o| f(o));
        }
        Node::Answer { then, otherwise, .. } => {
            f(then);
            f(otherwise);
        }
        _ => {}
    }
}

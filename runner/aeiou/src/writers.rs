//! Whose writes an `as_written` object holds, read off the document (rule V4; RC4, 2026-12-30).
//! A walk knows its own writes and no other's, so the end of its furthest one is the object's
//! size where the document gives the object one writer, and less than its size where another
//! instance or another lane may write it too: ior-hard's one file, on several hosts read past
//! the reader's own last block. Nothing here depends on the instance, the host, or their count
//! a host: the answer is the document's, at its parameters and `replicas`.

use std::collections::{BTreeMap, HashMap};

use crate::ast::{each_child, ActorAttr, Expr, ExprLike, ExprNode, Handle, Node, OpenFlag, Repeat};
use crate::eval::Model;

/// Who may write the objects of a namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Writers {
    /// One walk an object: its name tells the instances (and the lanes) apart, or one of them
    /// alone writes; or every instance writes the same bytes' places. The end of a walk's own
    /// furthest write is then the object's.
    One,
    /// Several may, as far as the document shows.
    Several,
    /// Every instance writes the same objects, their names and whether they are written the
    /// same for all, and where in them may differ.
    Every,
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

struct Site<'a> {
    actor: &'a str,
    ns: &'a str,
    /// By the axes around the write, the actor's first; `None` where nothing does.
    by: Vec<Option<By>>,
    /// Issued by a body the walk that reads never sees the writes of (a worker's, an eviction's).
    apart: bool,
    /// The same objects in every instance, and under the same conditions.
    common: bool,
    /// Every instance writes to the same end, as far as the statement itself says.
    alike: bool,
    /// At the file's position, not one it states.
    at_position: bool,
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
    apart: bool,
    sites: Vec<Site<'a>>,
    /// The namespaces whose files' positions may differ between instances, or that are appended to.
    adrift: Vec<&'a str>,
}

/// Each namespace's writers, by its index in the model.
pub fn of(model: &Model<'_>) -> Vec<Writers> {
    // a count that does not evaluate is refused where the walk begins; here, more than one
    let counts: HashMap<&str, i64> = crate::vm::actor_counts(model).unwrap_or_default().into_iter().collect();
    let (mut sites, mut adrift) = (Vec::new(), Vec::new());
    for (name, a) in &model.ast.actors {
        let mut s = Scan { actor: name, lets: HashMap::new(), lanes: vec![], conds: vec![], apart: false, sites, adrift };
        s.bind(&a.body);
        s.body(&a.body);
        (sites, adrift) = (s.sites, s.adrift);
    }
    model.namespaces.iter().map(|ns| writers(&sites.iter().filter(|s| s.ns == ns.name).collect::<Vec<_>>(), &counts, alike(&sites, &adrift, ns.name, 0))).collect()
}

/// Whether every instance that writes an object of `ns` writes it to one end.
fn alike(sites: &[Site<'_>], adrift: &[&str], ns: &str, depth: usize) -> bool {
    depth < DEPTH && sites.iter().filter(|s| s.ns == ns).all(|s| s.alike && !(s.at_position && adrift.contains(&ns)) && s.from.iter().all(|f| alike(sites, adrift, f, depth + 1)))
}

fn writers(sites: &[&Site<'_>], counts: &HashMap<&str, i64>, alike: bool) -> Writers {
    let Some(first) = sites.first() else { return Writers::One };
    let many = |s: &Site| counts.get(s.actor).is_none_or(|n| *n > 1);
    let same = alike && sites.iter().all(|s| s.common);
    let one = sites.iter().all(|s| {
        s.actor == first.actor && !s.apart && s.by.len() == first.by.len()
            && s.by.iter().zip(&first.by).enumerate().all(|(axis, (b, f))| (axis == 0 && (same || !many(s))) || (b.is_some() && b == f))
    });
    if one {
        Writers::One
    } else if sites.iter().any(|s| s.common && many(s)) {
        Writers::Every
    } else {
        Writers::Several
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
        for n in nodes {
            match n {
                Node::Write { file, len, offset, repeat, .. } => self.write(file, [Some(len), offset.as_ref(), repeat.as_ref()], offset.is_none(), vec![]),
                Node::Truncate { file, len, .. } | Node::Ftruncate { file, len, .. } => self.write(file, [Some(len), None, None], false, vec![]),
                Node::Fallocate { file, offset, len, .. } => self.write(file, [Some(len), offset.as_ref(), None], false, vec![]),
                Node::Rename { from, to, .. } => {
                    let from = self.objects(from).into_iter().map(|o| o.0).collect();
                    self.write(to, [None; 3], false, from);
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
                    self.adrift.extend(found.into_iter().map(|o| o.0));
                }
                Node::Parallel { index, body, .. } | Node::Loader { index, body, .. } => {
                    self.lanes.push(index);
                    self.body(body);
                    self.lanes.pop();
                }
                Node::Loop { from, to, step, body, .. } => {
                    // how often it runs is a condition of what it writes
                    let n = self.conds.len();
                    self.conds.extend([from.as_ref(), Some(to), step.as_ref()].into_iter().flatten().map(|e| (e, false)));
                    self.body(body);
                    self.conds.truncate(n);
                }
                Node::Cond { test, then, otherwise } => {
                    self.conds.push((test, true));
                    self.body(then);
                    self.conds.pop();
                    if let Some(o) = otherwise {
                        self.conds.push((test, false));
                        self.body(o);
                        self.conds.pop();
                    }
                }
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
        }
    }

    /// A write through `h`: a site for each object it may name.
    fn write(&mut self, h: &'a Handle, extent: [Option<&'a Expr>; 3], at_position: bool, from: Vec<&'a str>) {
        for (ns, fields) in self.objects(h) {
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
            self.sites.push(Site { actor: self.actor, ns, by, apart: self.apart, common, alike, at_position, from: from.clone() });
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

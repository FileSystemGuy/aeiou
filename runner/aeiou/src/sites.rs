//! Site annotation. A draw's site is its structural path in the tree, the JSON pointer of the
//! object that holds the `draw` or `pick` key (`schema/README.md` §1, "No site
//! ids"). This walk mirrors the JSON structure exactly and stores `rng::site_hash(pointer)`
//! in each node's `site` cell. Under a document's `sites: "binding"` (contract 0.40, brief item
//! 91) the pointer of a draw in a binding's value starts from the binding's name,
//! `/binding/NAME/value/...`, so the statements around it move nothing; one in a body outside
//! a binding's value is listed for rule V45.

use crate::ast::*;
use crate::rng::site_hash;

///
/// Once: `ast::parse` annotates and then splices the `group`s away (contract 0.35), after which
/// a walk of the document's pointers would no longer find a group's draws where they stood.
pub fn annotate(ast: &Ast) {
    if ast.prev_names.get().is_some() {
        return;
    }
    let mut p = Path { binding: ast.sites.as_deref() == Some("binding"), ..Path::default() };
    for (name, param) in &ast.params {
        if let Some(d) = &param.default {
            p.with(&["params", name, "default"], |p| pvalue(d, p));
        }
    }
    for (name, ds) in &ast.datasets {
        p.with(&["datasets", name], |p| {
            p.with(&["count"], |p| expr(&ds.count, p));
            p.with(&["size"], |p| distref(&ds.size, p));
            for (k, e) in [("samples_per_file", &ds.samples_per_file), ("chunk", &ds.chunk), ("slot", &ds.slot)] {
                if let Some(e) = e {
                    p.with(&[k], |p| expr(e, p));
                }
            }
            if let Some(i) = &ds.inventory {
                p.with(&["inventory", "entry"], |p| expr(&i.entry, p));
            }
            if let Some(l) = ds.format.as_ref().and_then(|f| f.framing.as_ref()) {
                p.with(&["format", "framing"], |p| framing(l, p));
            }
        });
    }
    for (name, ns) in &ast.namespaces {
        if let NsSize::Expr(e) = &ns.size {
            p.with(&["namespaces", name, "size"], |p| expr(e, p));
        }
    }
    for (name, actor) in &ast.actors {
        p.with(&["actors", name], |p| {
            if let Some(c) = &actor.count {
                p.with(&["count"], |p| expr(c, p));
            }
            p.in_body = true;
            p.with(&["body"], |p| body(&actor.body, p));
            p.in_body = false;
        });
    }
    // the `let`s a `prev` reads keep their last two values as they are evaluated (`vm.rs`)
    ast.demand_now.store(p.demand_now, std::sync::atomic::Ordering::Relaxed);
    let _ = ast.unbound.set(std::mem::take(&mut p.unbound));
    let _ = ast.prev_names.set(std::mem::take(&mut p.prev));
}

/// Every field named, so one added to the contract cannot be left without its site.
fn framing(l: &FramingSpec, p: &mut Path) {
    let FramingSpec { unit, file_header, file_header_per_sample, file_header_per_unit, file_footer, file_footer_per_sample, file_footer_per_unit, file_align, unit_header, unit_header_per_sample, unit_footer, unit_footer_per_sample, unit_align, columns, writer: _ } = l;
    let mut each = |at: &[&str], e: &Option<Expr>| {
        if let Some(e) = e {
            p.with(at, |p| expr(e, p));
        }
    };
    for (k, e) in [("unit", unit), ("file_header", file_header), ("file_header_per_sample", file_header_per_sample), ("file_header_per_unit", file_header_per_unit), ("file_footer", file_footer), ("file_footer_per_sample", file_footer_per_sample), ("file_footer_per_unit", file_footer_per_unit), ("file_align", file_align), ("unit_header", unit_header), ("unit_header_per_sample", unit_header_per_sample), ("unit_footer", unit_footer), ("unit_footer_per_sample", unit_footer_per_sample), ("unit_align", unit_align)] {
        each(&[k], e);
    }
    for (i, c) in columns.iter().flatten().enumerate() {
        let ColumnSpec { header, fixed, weight: _, row_header, row_footer, row_align, align } = c;
        for (k, e) in [("header", header), ("fixed", fixed), ("row_header", row_header), ("row_footer", row_footer), ("row_align", row_align), ("align", align)] {
            each(&["columns", &i.to_string(), k], e);
        }
    }
}

#[derive(Default)]
struct Path {
    parts: Vec<String>,
    /// The names `prev` reads, anywhere in the document (contract 0.15).
    prev: std::collections::HashSet<String>,
    /// An expression reads `demand_now` (contract 0.37).
    demand_now: bool,
    /// The document's `sites: "binding"` (contract 0.40).
    binding: bool,
    /// Walking an actor's body, and in it a binding's value.
    in_body: bool,
    bound: bool,
    /// The draws in a body outside a binding's value, under `binding` (V45).
    unbound: Vec<(String, &'static str)>,
}

impl Path {
    fn with<R>(&mut self, segs: &[&str], f: impl FnOnce(&mut Path) -> R) -> R {
        for s in segs {
            self.parts.push(escape(s));
        }
        let r = f(self);
        for _ in segs {
            self.parts.pop();
        }
        r
    }

    /// A draw, `pick`, or `fresh` here: its site, and under `binding`, one outside a binding's
    /// value in a body listed.
    fn site(&mut self, what: &'static str) -> u64 {
        let ptr = self.pointer();
        if self.binding && self.in_body && !self.bound {
            self.unbound.push((ptr[1..].to_string(), what));
        }
        site_hash(&ptr)
    }

    /// Under `binding`, walk a binding's parts from its name: `/binding/NAME/...`.
    fn named<R>(&mut self, k: &str, name: &str, f: impl FnOnce(&mut Path) -> R) -> R {
        if !self.binding {
            return self.with(&[k], f);
        }
        let outer = std::mem::replace(&mut self.parts, vec!["binding".into(), escape(name)]);
        let was = std::mem::replace(&mut self.bound, true);
        let r = f(self);
        self.parts = outer;
        self.bound = was;
        r
    }

    fn pointer(&self) -> String {
        let mut s = String::new();
        for p in &self.parts {
            s.push('/');
            s.push_str(p);
        }
        s
    }
}

fn escape(s: &str) -> String {
    s.replace('~', "~0").replace('/', "~1")
}

fn pvalue(v: &PValue, p: &mut Path) {
    match v {
        PValue::Dist(d) => dist(d, p),
        PValue::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                p.with(&[&i.to_string()], |p| pvalue(x, p));
            }
        }
        PValue::Scalar(_) => {}
    }
}

fn dist(d: &Dist, p: &mut Path) {
    match d {
        Dist::Const(e) => p.with(&["const"], |p| expr(e, p)),
        Dist::Uniform { lo, hi } => {
            p.with(&["uniform", "lo"], |p| expr(lo, p));
            p.with(&["uniform", "hi"], |p| expr(hi, p));
        }
        Dist::Uniform64 {} | Dist::Zipf { .. } | Dist::Hotset { .. } | Dist::Empirical { .. } => {}
        Dist::Normal { mean, sd, min, max } => {
            p.with(&["normal", "mean"], |p| expr(mean, p));
            p.with(&["normal", "sd"], |p| expr(sd, p));
            if let Some(e) = min {
                p.with(&["normal", "min"], |p| expr(e, p));
            }
            if let Some(e) = max {
                p.with(&["normal", "max"], |p| expr(e, p));
            }
        }
        Dist::Lognormal { median, min, max, .. } => {
            p.with(&["lognormal", "median"], |p| expr(median, p));
            if let Some(e) = min {
                p.with(&["lognormal", "min"], |p| expr(e, p));
            }
            if let Some(e) = max {
                p.with(&["lognormal", "max"], |p| expr(e, p));
            }
        }
        Dist::Mixture(arms) => {
            for (i, arm) in arms.iter().enumerate() {
                if let Some(d) = &arm.dist {
                    p.with(&["mixture", &i.to_string(), "dist"], |p| distref(d, p));
                }
            }
        }
    }
}

fn distref(d: &DistRef, p: &mut Path) {
    match d {
        DistRef::Dist(d) => dist(d, p),
        DistRef::Expr(e) => expr(e, p),
    }
}

fn exprlike(v: &ExprLike, p: &mut Path) {
    match v {
        ExprLike::Expr(e) => expr(e, p),
        ExprLike::Dist(d) => dist(d, p),
        ExprLike::Handle(h) => handle(h, p),
    }
}

fn expr(e: &Expr, p: &mut Path) {
    let node = match e {
        Expr::Lit(_) => return,
        Expr::Node(n) => n.as_ref(),
    };
    match node {
        ExprNode::Param(_) | ExprNode::Index(_) | ExprNode::Ref(_) | ExprNode::Actor(_) | ExprNode::Len(_) | ExprNode::Sum(_) | ExprNode::Count(_) | ExprNode::Dirs(_)
        | ExprNode::Now(_) | ExprNode::Cached(_) | ExprNode::Victim(_) | ExprNode::Member(_) | ExprNode::Clock(_) | ExprNode::Word(_) | ExprNode::Field(_) => {}
        ExprNode::DemandNow(_) => p.demand_now = true,
        ExprNode::Used(c) | ExprNode::Entries(c) => {
            if let Some(i) = c.index() {
                let what = if matches!(node, ExprNode::Used(_)) { "used" } else { "entries" };
                p.with(&[what, "index"], |p| expr(i, p));
            }
        }
        ExprNode::Published(arg) => {
            if let Some(g) = arg.group() {
                p.with(&["published", "group"], |p| expr(g, p));
            }
        }
        ExprNode::Entry { group, index, .. } => {
            if let Some(g) = group {
                p.with(&["entry", "group"], |p| expr(g, p));
            }
            p.with(&["entry", "index"], |p| expr(index, p))
        }
        ExprNode::Prev { name, init } => {
            p.prev.insert(name.clone());
            p.with(&["prev", "init"], |p| expr(init, p));
        }
        ExprNode::At { index, .. } => p.with(&["at", "index"], |p| expr(index, p)),
        ExprNode::Draw(d) => {
            d.site.set(p.site("draw"));
            p.with(&["draw"], |p| distref(&d.dist, p));
        }
        ExprNode::Elem { index, .. } => p.with(&["elem", "index"], |p| expr(index, p)),
        ExprNode::Run { from, .. } => p.with(&["run", "from"], |p| expr(from, p)),
        ExprNode::Below { bound, .. } => p.with(&["below", "bound"], |p| expr(bound, p)),
        ExprNode::Size(h) => p.with(&["size"], |p| handle(h, p)),
        ExprNode::Offset(h) => p.with(&["offset"], |p| handle(h, p)),
        ExprNode::UnitIndex(h) => p.with(&["unit_index"], |p| handle(h, p)),
        ExprNode::Units(h) => p.with(&["units"], |p| handle(h, p)),
        ExprNode::Chunks(h) => p.with(&["chunks"], |p| handle(h, p)),
        ExprNode::Add(a) => args(a, "add", p),
        ExprNode::Sub(a) => args(a, "sub", p),
        ExprNode::Mul(a) => args(a, "mul", p),
        ExprNode::Div(a) => args(a, "div", p),
        ExprNode::Mod(a) => args(a, "mod", p),
        ExprNode::CeilDiv(a) => args(a, "ceil_div", p),
        ExprNode::Min(a) => args(a, "min", p),
        ExprNode::Max(a) => args(a, "max", p),
        ExprNode::Eq(a) => args(a, "eq", p),
        ExprNode::Ne(a) => args(a, "ne", p),
        ExprNode::Lt(a) => args(a, "lt", p),
        ExprNode::Le(a) => args(a, "le", p),
        ExprNode::Gt(a) => args(a, "gt", p),
        ExprNode::Ge(a) => args(a, "ge", p),
        ExprNode::And(a) => args(a, "and", p),
        ExprNode::Or(a) => args(a, "or", p),
        ExprNode::Neg(e) => p.with(&["neg"], |p| expr(e, p)),
        ExprNode::Not(e) => p.with(&["not"], |p| expr(e, p)),
        ExprNode::Cond(c) => {
            p.with(&["cond", "if"], |p| expr(&c.test, p));
            p.with(&["cond", "then"], |p| exprlike(&c.then, p));
            p.with(&["cond", "else"], |p| exprlike(&c.otherwise, p));
        }
        ExprNode::Fresh(f) => {
            f.site.set(p.site("fresh"));
            p.with(&["fresh"], |p| expr(&f.n, p));
        }
        ExprNode::Shared { id, n } => {
            p.with(&["shared", "id"], |p| expr(id, p));
            p.with(&["shared", "n"], |p| expr(n, p));
        }
        ExprNode::Prefix(a) => args(a, "prefix", p),
        ExprNode::Cat(a) => args(a, "cat", p),
        ExprNode::SeqLen(e) => p.with(&["seq_len"], |p| expr(e, p)),
        ExprNode::NameMatches(nm) => p.with(&["name_matches", "of"], |p| handle(&nm.of, p)),
        ExprNode::Table(t) => {
            p.with(&["table", "at"], |p| expr(&t.at, p));
            for (k, b) in [("from", &t.from), ("keys", &t.keys)] {
                if let Some(crate::ast::Bounds::List(l)) = b {
                    for (i, e) in l.iter().enumerate() {
                        p.with(&["table", k, &i.to_string()], |p| expr(e, p));
                    }
                }
            }
            for (i, v) in t.values.iter().flatten().enumerate() {
                p.with(&["table", "values", &i.to_string()], |p| exprlike(v, p));
            }
            if let Some(e) = &t.otherwise {
                p.with(&["table", "else"], |p| exprlike(e, p));
            }
        }
        ExprNode::Permute(pm) => {
            p.with(&["permute", "n"], |p| expr(&pm.n, p));
            p.with(&["permute", "seed"], |p| expr(&pm.seed, p));
            p.with(&["permute", "at"], |p| expr(&pm.at, p));
        }
        ExprNode::ChunkKey { seq, chunk, per } => {
            p.with(&["chunk_key", "seq"], |p| expr(seq, p));
            p.with(&["chunk_key", "chunk"], |p| expr(chunk, p));
            p.with(&["chunk_key", "per"], |p| expr(per, p));
        }
    }
}

fn args(a: &[Expr], key: &str, p: &mut Path) {
    for (i, e) in a.iter().enumerate() {
        p.with(&[key, &i.to_string()], |p| expr(e, p));
    }
}

fn handle(h: &Handle, p: &mut Path) {
    match h {
        Handle::Ref(_) | Handle::Consume(_) | Handle::Inventory(_) => {}
        Handle::File(f) => {
            if let Some(e) = &f.id {
                p.with(&["file", "id"], |p| expr(e, p));
            }
            if let Some(of) = &f.of {
                p.with(&["file", "of"], |p| handle(of, p));
            }
            if let Some(e) = &f.chunk {
                p.with(&["file", "chunk"], |p| expr(e, p));
            }
        }
        Handle::Dir { id, .. } => p.with(&["dir", "id"], |p| expr(id, p)),
        Handle::Object { fields, .. } => {
            for (name, e) in fields {
                p.with(&["object", "fields", name], |p| expr(e, p));
            }
        }
        Handle::Pick(pick) => {
            pick.site.set(p.site("pick"));
            if let Some(d) = &pick.dist {
                p.with(&["pick", "dist"], |p| distref(d, p));
            }
        }
        Handle::Unit(u) => {
            p.with(&["unit", "of"], |p| handle(&u.of, p));
            if let Some(e) = &u.index {
                p.with(&["unit", "index"], |p| expr(e, p));
            }
        }
        Handle::Column(c) => {
            p.with(&["column", "of"], |p| handle(&c.of, p));
            p.with(&["column", "index"], |p| expr(&c.index, p));
        }
    }
}

fn body(nodes: &[Node], p: &mut Path) {
    for (i, n) in nodes.iter().enumerate() {
        p.with(&[&i.to_string()], |p| node(n, p));
    }
}

/// The expressions of a key range (contract 0.23).
fn keys_of(keys: &Keys, k: &str, p: &mut Path) {
    if let Some(e) = &keys.from {
        p.with(&[k, "keys", "from"], |p| expr(e, p));
    }
    p.with(&[k, "keys", "count"], |p| expr(&keys.count, p));
    p.with(&[k, "keys", "key"], |p| expr(&keys.key, p));
}

fn node(n: &Node, p: &mut Path) {
    let k = n.kind();
    match n {
        Node::Let { name, value } => p.named(k, name, |p| p.with(&["value"], |p| exprlike(value, p))),
        Node::Loop { from, to, step, body: b, .. } => {
            if let Some(e) = from {
                p.with(&[k, "from"], |p| expr(e, p));
            }
            p.with(&[k, "to"], |p| expr(to, p));
            if let Some(e) = step {
                p.with(&[k, "step"], |p| expr(e, p));
            }
            p.with(&[k, "body"], |p| body(b, p));
        }
        Node::Parallel { width, from, step, body: b, .. } => {
            p.with(&[k, "width"], |p| expr(width, p));
            for (f, e) in [("from", from), ("step", step)] {
                if let Some(e) = e {
                    p.with(&[k, f], |p| expr(e, p));
                }
            }
            p.with(&[k, "body"], |p| body(b, p));
        }
        Node::Channel { capacity, .. } => p.with(&[k, "capacity"], |p| expr(capacity, p)),
        Node::Put { seq, .. } => p.with(&[k, "seq"], |p| expr(seq, p)),
        Node::Take { .. } | Node::Barrier { .. } | Node::Trace { .. } => {}
        Node::Loader { workers, prefetch, batches, body: b, .. } => {
            p.with(&[k, "workers"], |p| expr(workers, p));
            p.with(&[k, "prefetch"], |p| expr(prefetch, p));
            p.with(&[k, "batches"], |p| expr(batches, p));
            p.with(&[k, "body"], |p| body(b, p));
        }
        Node::Compute { ns, recompute } => {
            p.with(&[k, "ns"], |p| expr(ns, p));
            if let Some(r) = recompute {
                p.with(&[k, "recompute"], |p| expr(r, p));
            }
        }
        Node::Timeline { caches, resources, workers, window, body: b, .. } => {
            if let Some(w) = window {
                for (f, e) in [("history", w.history.as_ref()), ("warmup", Some(&w.warmup)), ("measured", Some(&w.measured))] {
                    if let Some(e) = e {
                        p.with(&[k, "window", f], |p| expr(e, p));
                    }
                }
            }
            for (i, t) in caches.iter().enumerate() {
                if let Some(e) = &t.capacity {
                    p.with(&[k, "caches", &i.to_string(), "capacity"], |p| expr(e, p));
                }
                if let Some(e) = &t.count {
                    p.with(&[k, "caches", &i.to_string(), "count"], |p| expr(e, p));
                }
                for (o, e) in t.order.iter().flatten().enumerate() {
                    p.with(&[k, "caches", &i.to_string(), "order", &o.to_string()], |p| expr(e, p));
                }
                if let Some(ev) = &t.evict {
                    for (f, e) in [("every", &ev.every), ("when", &ev.when), ("count", &ev.count)] {
                        p.with(&[k, "caches", &i.to_string(), "evict", f], |p| expr(e, p));
                    }
                }
                if let Some(oe) = &t.on_evict {
                    p.with(&[k, "caches", &i.to_string(), "on_evict", "lanes"], |p| expr(&oe.lanes, p));
                    p.with(&[k, "caches", &i.to_string(), "on_evict", "body"], |p| body(&oe.body, p));
                }
            }
            for (i, r) in resources.iter().enumerate() {
                p.with(&[k, "resources", &i.to_string(), "capacity"], |p| expr(&r.capacity, p));
                if let Some(e) = &r.count {
                    p.with(&[k, "resources", &i.to_string(), "count"], |p| expr(e, p));
                }
            }
            for (i, w) in workers.iter().enumerate() {
                p.with(&[k, "workers", &i.to_string(), "lanes"], |p| expr(&w.lanes, p));
                p.with(&[k, "workers", &i.to_string(), "staging"], |p| expr(&w.staging, p));
            }
            p.with(&[k, "body"], |p| body(b, p))
        }
        Node::Submit { body: b, .. } => p.with(&[k, "body"], |p| body(b, p)),
        Node::Span { key, close, body: b, .. } => {
            for (f, e) in [("key", key), ("close", close)] {
                if let Some(e) = e {
                    p.with(&[k, f], |p| expr(e, p));
                }
            }
            p.with(&[k, "body"], |p| body(b, p))
        }
        Node::Count { n, .. } => p.with(&[k, "n"], |p| expr(n, p)),
        Node::Emit { value, .. } => p.with(&[k, "value"], |p| expr(value, p)),
        Node::Hook { .. } => {}
        Node::Answered { from, count, body: b, .. } => {
            if let Some(e) = from {
                p.with(&[k, "from"], |p| expr(e, p));
            }
            p.with(&[k, "count"], |p| expr(count, p));
            p.with(&[k, "body"], |p| body(b, p));
        }
        Node::Answer { op, plan, then, otherwise, .. } => {
            p.with(&[k, "op"], |p| node(op, p));
            p.with(&[k, "plan"], |p| expr(plan, p));
            p.with(&[k, "then"], |p| body(then, p));
            p.with(&[k, "else"], |p| body(otherwise, p));
        }
        Node::Acquire { n, index, .. } => {
            if let Some(e) = index {
                p.with(&[k, "index"], |p| expr(e, p));
            }
            p.with(&[k, "n"], |p| expr(n, p))
        }
        Node::Release { .. } | Node::Set { .. } | Node::Keep {} => {}
        Node::Touch { keys, index, .. } | Node::Holds { keys, index, .. } => {
            if let Some(e) = index {
                p.with(&[k, "index"], |p| expr(e, p));
            }
            keys_of(keys, k, p)
        }
        Node::Store { keys, size, index, .. } => {
            if let Some(e) = index {
                p.with(&[k, "index"], |p| expr(e, p));
            }
            keys_of(keys, k, p);
            if let Some(e) = size {
                p.with(&[k, "size"], |p| expr(e, p));
            }
        }
        Node::Publish { group, values, .. } => {
            if let Some(g) = group {
                p.with(&[k, "group"], |p| expr(g, p));
            }
            for (name, e) in values {
                p.with(&[k, "values", name], |p| expr(e, p));
            }
        }
        Node::Demand { values } => {
            for (name, e) in values {
                p.with(&[k, "values", name], |p| expr(e, p));
            }
        }
        Node::Array { name, count, value, .. } => p.named(k, name, |p| {
            p.with(&["count"], |p| expr(count, p));
            p.with(&["value"], |p| expr(value, p));
        }),
        Node::Cond { test, then, otherwise } => {
            p.with(&[k, "if"], |p| expr(test, p));
            p.with(&[k, "then"], |p| body(then, p));
            if let Some(b) = otherwise {
                p.with(&[k, "else"], |p| body(b, p));
            }
        }
        // a measured group's `key` and `close` (contract 0.39) are walked here: the splice makes
        // the group a `Span` after this
        Node::Group { name, key, close, body: b, .. } => {
            // its draws keyed by its name and their path within it, wherever it stands; under
            // `binding` a group keys nothing: its draws are its bindings'
            let outer = (!p.binding).then(|| std::mem::replace(&mut p.parts, vec!["group".into(), escape(name)]));
            let at: &[&str] = if outer.is_some() { &[] } else { &[k] };
            p.with(at, |p| {
                for (f, e) in [("key", key), ("close", close)] {
                    if let Some(e) = e {
                        p.with(&[f], |p| expr(e, p));
                    }
                }
                p.with(&["body"], |p| body(b, p));
            });
            if let Some(outer) = outer {
                p.parts = outer;
            }
        }
        Node::Phase { name, body: b } => {
            p.with(&[k, "name"], |p| expr(name, p));
            p.with(&[k, "body"], |p| body(b, p));
        }
        Node::Open { file, .. } => p.with(&[k, "file"], |p| handle(file, p)),
        Node::Close(f) | Node::Fstat(f) | Node::Stat(f) | Node::Fsync(f) | Node::Fdatasync(f) | Node::Unlink(f) => {
            p.with(&[k, "file"], |p| handle(&f.file, p))
        }
        Node::Access { file, .. } => p.with(&[k, "file"], |p| handle(file, p)),
        Node::Read { file, len, offset, repeat, .. } => {
            p.with(&[k, "file"], |p| handle(file, p));
            p.with(&[k, "len"], |p| expr(len, p));
            if let Some(e) = offset {
                p.with(&[k, "offset"], |p| expr(e, p));
            }
            if let Some(Repeat::Count(e)) = repeat {
                p.with(&[k, "repeat"], |p| expr(e, p));
            }
        }
        Node::Write { file, len, offset, repeat, .. } => {
            p.with(&[k, "file"], |p| handle(file, p));
            p.with(&[k, "len"], |p| expr(len, p));
            if let Some(e) = offset {
                p.with(&[k, "offset"], |p| expr(e, p));
            }
            if let Some(e) = repeat {
                p.with(&[k, "repeat"], |p| expr(e, p));
            }
        }
        Node::Lseek { file, offset, .. } => {
            p.with(&[k, "file"], |p| handle(file, p));
            p.with(&[k, "offset"], |p| expr(offset, p));
        }
        Node::Ioctl { file, .. } => p.with(&[k, "file"], |p| handle(file, p)),
        Node::Fadvise { file, offset, len, .. } => {
            p.with(&[k, "file"], |p| handle(file, p));
            if let Some(e) = offset {
                p.with(&[k, "offset"], |p| expr(e, p));
            }
            if let Some(e) = len {
                p.with(&[k, "len"], |p| expr(e, p));
            }
        }
        Node::Ftruncate { file, len, .. } | Node::Truncate { file, len, .. } => {
            p.with(&[k, "file"], |p| handle(file, p));
            p.with(&[k, "len"], |p| expr(len, p));
        }
        Node::Fallocate { file, offset, len, .. } => {
            p.with(&[k, "file"], |p| handle(file, p));
            if let Some(e) = offset {
                p.with(&[k, "offset"], |p| expr(e, p));
            }
            p.with(&[k, "len"], |p| expr(len, p));
        }
        Node::Mkdir { dir, .. } | Node::Rmdir { dir, .. } | Node::Readdir { dir, .. } => p.with(&[k, "dir"], |p| handle(dir, p)),
        Node::Rename { from, to, .. } => {
            p.with(&[k, "from"], |p| handle(from, p));
            p.with(&[k, "to"], |p| handle(to, p));
        }
    }
}

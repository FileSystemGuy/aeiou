//! The lowering of an abstract once its parameters are resolved (brief item 94, decided by the
//! user 2026-12-18, `DESIGN_REVIEW.md` §3.100, "Brief item 94, the profile and a design"): a
//! subexpression of parameters and literals alone is folded to its value, so the VM evaluates it
//! once, not at every op that needs it.
//!
//! The fold is made on the document's JSON and the result parsed again. A subtree is folded
//! only when every node of it is pure arithmetic, logic, a choice, or a parameter's scalar, and
//! it evaluates without error: an error leaves it as written, to fail where and when it did. A
//! draw, a fresh sequence, an index, a reference, anything of the lane or the run is never in a
//! folded subtree, so no draw's site moves (its JSON pointer or its binding's path), and a
//! folded document walks the ops, the fingerprint, and the demand the written one does. A
//! table's bounds named by a parameter array become the array's values, when in order (V52), so
//! the order is checked here once. Nothing of the contract changes: what is lowered is the
//! runner's copy, never the abstract its hash and lock are of.

use std::collections::BTreeSet;

use anyhow::Result;
use serde_json::{Map, Value as J};

use crate::ast::{Ast, Expr, Literal, PValue};
use crate::eval::{Config, Model, Params, Value};

/// The single-key nodes a folded subtree may hold.
const PURE: &[&str] = &[
    "add", "sub", "mul", "div", "mod", "ceil_div", "min", "max", "neg", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not", "cond",
    "param", "elem", "len", "sum", "table",
];

/// The keys whose object is a map from names, never a node: the document's own maps, and an
/// object's and a namespace's `fields` (and `values`, below).
const MAPS: &[&str] = &["params", "datasets", "namespaces", "actors", "fields"];

/// `ast`'s document `doc` lowered under `params`: the document with its parameter-only
/// subexpressions folded, parsed.
pub fn lowered(doc: &J, ast: &Ast, cfg: &Config, params: &Params) -> Result<Ast> {
    let folded = fold_doc(doc, ast, cfg, params);
    crate::ast::parse(&serde_json::to_string(&folded)?)
}

/// `doc` with its parameter-only subexpressions folded (`lowered`'s first half, for its tests).
pub fn fold_doc(doc: &J, ast: &Ast, cfg: &Config, params: &Params) -> J {
    let mut bound = BTreeSet::new();
    bound_names(doc, &mut bound);
    let f = Folder { ast, cfg, params, bound };
    let mut out = doc.clone();
    if let J::Object(top) = &mut out {
        for (k, v) in top.iter_mut() {
            // the parameters' declarations hold their defaults, not expressions of the run
            if k != "params" {
                f.walk(v, Some(k));
            }
        }
    }
    out
}

/// Every name a body binds, and more (any string under a key that names a binding): an `elem`,
/// `len`, `sum`, or `table` that reads one of these reads a computed array, not a parameter, and
/// is never folded.
pub fn bound_names(v: &J, out: &mut BTreeSet<String>) {
    match v {
        J::Object(m) => {
            for (k, x) in m {
                if matches!(k.as_str(), "name" | "index" | "bind" | "found" | "taken") {
                    if let J::String(s) = x {
                        out.insert(s.clone());
                    }
                }
                bound_names(x, out);
            }
        }
        J::Array(a) => a.iter().for_each(|x| bound_names(x, out)),
        _ => {}
    }
}

struct Folder<'a> {
    ast: &'a Ast,
    cfg: &'a Config,
    params: &'a Params,
    bound: BTreeSet<String>,
}

impl Folder<'_> {
    /// Fold below `v`, then `v` itself when it is a pure node of constant operands. `key` is
    /// the key `v` stands under in its parent object, if any.
    fn walk(&self, v: &mut J, key: Option<&str>) {
        match v {
            J::Array(a) => a.iter_mut().for_each(|x| self.walk(x, None)),
            J::Object(m) => {
                // a table's and an empirical distribution's `values` are lists: an object there
                // is a `publish`'s or a `demand`'s map
                let is_map = key.is_some_and(|k| MAPS.contains(&k) || k == "values");
                for (k, x) in m.iter_mut() {
                    self.walk(x, if is_map { None } else { Some(k.as_str()) });
                }
                if is_map {
                    return;
                }
                if let Some(lit) = self.fold(m) {
                    *v = lit;
                }
            }
            _ => {}
        }
    }

    /// The value of node `m` when it is pure and its operands constant, as a JSON scalar.
    fn fold(&self, m: &mut Map<String, J>) -> Option<J> {
        if m.len() != 1 {
            return None;
        }
        let (k, x) = m.iter_mut().next()?;
        if !PURE.contains(&k.as_str()) {
            return None;
        }
        let ok = match k.as_str() {
            "param" => match x.as_str() {
                Some(name) => match self.params.values.get(name) {
                    Some(PValue::Scalar(_)) => true,
                    Some(_) => false,
                    None => self.params.scale.get(name).is_some(),
                },
                None => false,
            },
            "len" | "sum" => x.as_str().is_some_and(|n| self.param_array(n)),
            "elem" => x.get("array").and_then(J::as_str).is_some_and(|n| self.param_array(n)) && x.get("index").is_some_and(scalar),
            "table" => self.table_constant(x),
            "cond" => ["if", "then", "else"].iter().all(|a| x.get(*a).is_some_and(scalar)),
            "neg" | "not" => scalar(x),
            _ => x.as_array().is_some_and(|a| a.iter().all(scalar)),
        };
        if !ok {
            return None;
        }
        let node = J::Object(std::iter::once((k.clone(), x.clone())).collect());
        self.evaluate(&node)
    }

    fn param_array(&self, name: &str) -> bool {
        !self.bound.contains(name) && matches!(self.params.values.get(name), Some(PValue::Array(_)))
    }

    /// Whether a table's every part is constant, its bounds named by a parameter array made
    /// the array's values first when they are in order (V52: bounds not decreasing, keys
    /// increasing): a table whose `at` varies is not folded, but its bounds are checked once.
    fn table_constant(&self, t: &mut J) -> bool {
        let Some(t) = t.as_object_mut() else { return false };
        for (b, exact) in [("from", false), ("keys", true)] {
            if let Some(J::String(name)) = t.get(b) {
                let name = name.clone();
                if self.bound.contains(&name) {
                    continue;
                }
                let Some(PValue::Array(a)) = self.params.values.get(&name) else { continue };
                let ints: Option<Vec<i64>> = a.iter().map(|p| match p {
                    PValue::Scalar(Literal::Int(n)) => Some(*n),
                    _ => None,
                }).collect();
                if let Some(ints) = ints.filter(|v| v.windows(2).all(|w| if exact { w[0] < w[1] } else { w[0] <= w[1] })) {
                    t.insert(b.to_string(), J::Array(ints.into_iter().map(J::from).collect()));
                }
            }
        }
        let list = |b: &str| t.get(b).is_none_or(|v| v.as_array().is_some_and(|a| a.iter().all(scalar)));
        t.get("at").is_some_and(scalar)
            && list("from")
            && list("keys")
            && list("values")
            && t.get("else").is_none_or(scalar)
    }

    /// `node` evaluated by a VM over this document and parameters, as a JSON scalar; none when
    /// it fails or its value is not a scalar.
    fn evaluate(&self, node: &J) -> Option<J> {
        let e: Expr = serde_json::from_value(node.clone()).ok()?;
        let stub = Model {
            ast: self.ast,
            cfg: self.cfg,
            params: self.params,
            datasets: Vec::new(),
            ds_index: Default::default(),
            namespaces: Vec::new(),
            ns_index: Default::default(),
            param_dists: Default::default(),
            traces: Default::default(),
            writers: Default::default(),
            projected: Default::default(),
        };
        let mut vm = crate::vm::Vm::new(&stub, "static", 0, self.cfg.replicas.max(1));
        match vm.eval_value(&e).ok()? {
            Value::None => Some(J::Null),
            Value::Bool(b) => Some(J::Bool(b)),
            Value::Int(n) => Some(J::from(n)),
            Value::Float(x) => serde_json::Number::from_f64(x).map(J::Number),
            Value::Str(s) => Some(J::String(s.to_string())),
            _ => None,
        }
    }
}

/// A JSON scalar: a literal, or a node already folded to one.
fn scalar(v: &J) -> bool {
    !matches!(v, J::Object(_) | J::Array(_))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn setup(text: &str) -> (crate::Loaded, Config) {
        let loaded = crate::load_str(text).unwrap_or_else(|e| panic!("{e:#}"));
        let cfg = Config { seed: 1, replicas: 2, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
        (loaded, cfg)
    }

    const DOC: &str = r#"{"ast": "0.43", "name": "t",
        "params": {"a": {"default": 3}, "arr": {"default": [1, 2, 5]}, "bad": {"default": [3, 1]}, "s": {"default": "x"}},
        "actors": {"gpu": {"body": [
            {"let": {"name": "x", "value": {"add": [{"param": "a"}, 2]}}},
            {"let": {"name": "y", "value": {"add": [{"param": "a"}, {"ref": "x"}]}}},
            {"let": {"name": "z", "value": {"div": [{"param": "a"}, 0]}}},
            {"let": {"name": "w", "value": {"table": {"at": {"ref": "y"}, "from": "arr"}}}},
            {"let": {"name": "v", "value": {"table": {"at": {"ref": "y"}, "from": "bad"}}}},
            {"let": {"name": "u", "value": {"elem": {"array": "arr", "index": {"sub": [{"param": "a"}, 1]}}}}},
            {"let": {"name": "k", "value": {"table": {"at": {"sub": [{"param": "a"}, 1]}, "keys": "arr", "values": [10, 20, 30], "else": 0}}}},
            {"let": {"name": "d", "value": {"draw": {"uniform": {"lo": 0, "hi": {"mul": [{"param": "a"}, {"param": "replicas"}]}}}}}},
            {"let": {"name": "c", "value": {"cond": {"if": {"gt": [{"param": "a"}, 1]}, "then": {"param": "s"}, "else": "y"}}}}
        ]}}}"#;

    /// A subexpression of parameters and literals alone is folded to its value; one that reads
    /// the lane is folded below it and kept; one that fails to evaluate is left as written to fail
    /// where it did; a draw stays where it stood; a table's bounds named by a parameter array are
    /// its values when in order, and kept as the name when not (V52's error is the run's).
    #[test]
    fn a_parameter_only_subexpression_is_folded_and_nothing_else() {
        let (loaded, cfg) = setup(DOC);
        let params = Params::new(&loaded.ast, &cfg).unwrap();
        let out = fold_doc(&loaded.doc, &loaded.ast, &cfg, &params);
        let value = |i: usize| out["actors"]["gpu"]["body"][i]["let"]["value"].clone();
        assert_eq!(value(0), json!(5));
        assert_eq!(value(1), json!({"add": [3, {"ref": "x"}]}));
        assert_eq!(value(2), json!({"div": [3, 0]}), "a division by zero is the run's to report");
        assert_eq!(value(3), json!({"table": {"at": {"ref": "y"}, "from": [1, 2, 5]}}));
        assert_eq!(value(4), json!({"table": {"at": {"ref": "y"}, "from": "bad"}}));
        assert_eq!(value(5), json!(5));
        assert_eq!(value(6), json!(20), "a table of constants is its chosen value");
        assert_eq!(value(7), json!({"draw": {"uniform": {"lo": 0, "hi": 6}}}), "the reserved `replicas` folds; the draw stays");
        assert_eq!(value(8), json!("x"));
        assert_eq!(out["params"], loaded.doc["params"], "the declarations are not touched");
        lowered(&loaded.doc, &loaded.ast, &cfg, &params).expect("the folded document parses");
    }

    /// A map from names is never read as a node, whatever its keys are named: an object's
    /// `fields`, a namespace's, a `demand`'s `values`; nor a name a body binds read as a
    /// parameter array.
    #[test]
    fn a_map_of_names_and_a_computed_array_are_never_folded() {
        let (loaded, cfg) = setup(DOC);
        let params = Params::new(&loaded.ast, &cfg).unwrap();
        let doc = json!({"namespaces": {"o": {"fields": {"len": "int"}}},
            "actors": {"g": {"body": [
                {"stat": {"object": {"namespace": "o", "fields": {"len": {"param": "a"}}}}},
                {"demand": {"values": {"min": [1, 2]}}},
                {"array": {"name": "arr", "count": 2, "index": "i", "value": 1}},
                {"let": {"name": "q", "value": {"len": "arr"}}},
                {"let": {"name": "r", "value": {"len": "bad"}}}]}}});
        let out = fold_doc(&doc, &loaded.ast, &cfg, &params);
        assert_eq!(out["namespaces"], doc["namespaces"]);
        let body = &out["actors"]["g"]["body"];
        assert_eq!(body[0]["stat"]["object"]["fields"], json!({"len": 3}), "the field's value folds, the map stays");
        assert_eq!(body[1]["demand"]["values"], json!({"min": [1, 2]}));
        assert_eq!(body[3]["let"]["value"], json!({"len": "arr"}), "`arr` is bound by the `array`, never the parameter");
        assert_eq!(body[4]["let"]["value"], json!(2));
    }
}

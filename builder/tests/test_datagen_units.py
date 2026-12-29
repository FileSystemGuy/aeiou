"""The Python datagen's pieces in this process (`aeiou/datagen.py`): its parameters, its
dataset-level expressions, its object endpoints, and `--endpoint`'s placement, each refusal
it states. The writers themselves are judged against the Rust datagen in `test_formats.py`."""
import pathlib

import pytest

from aeiou import datagen, usage
from aeiou.nodes import BuildError


def test_param_values_layers_the_sets_and_the_overrides_over_the_defaults_and_adds_the_scale():
    ast = {"params": {"a": {"default": 1}, "b": {"default": 2}, "tp": {"default": 2}}}
    sets = [{"params": {"a": {"locked": 5}, "b": {"required": True}, "pp": {"default": 3}}}]
    v = datagen.param_values(ast, sets, [("c", "[1, 2]"), ("d", "not json")], 4)
    assert v == {"a": 5, "tp": 2, "pp": 3, "c": [1, 2], "d": "not json", "replicas": 4, "gpus": 24}


def test_substitute_refuses_a_param_with_no_value_and_copies_one_with_a_value():
    values = {"x": [1]}
    got = datagen.substitute({"k": [{"param": "x"}, 3]}, values)
    assert got == {"k": [[1], 3]}
    got["k"][0].append(2)
    assert values == {"x": [1]}
    with pytest.raises(BuildError, match="param `y` has no value"):
        datagen.substitute({"param": "y"}, values)


@pytest.mark.parametrize("x,want", [
    (True, 1), (7, 7), (2.6, 3),
    ({"add": [2, 3]}, 5), ({"sub": [2, 3]}, -1), ({"mul": [2, 3]}, 6),
    ({"div": [7, 2]}, 3), ({"div": [7, 0]}, 0), ({"mod": [7, 4]}, 3), ({"mod": [7, 0]}, 0),
    ({"ceil_div": [7, 2]}, 4), ({"ceil_div": [7, 0]}, 0), ({"min": [7, 2]}, 2), ({"max": [7, 2]}, 7),
    ({"neg": {"add": [1, 1]}}, -2),
])
def test_ev_evaluates_a_dataset_level_expression(x, want):
    assert datagen.ev(x) == want


@pytest.mark.parametrize("x", ["text", {"draw": [1, 2]}, {"add": [1, 2], "sub": [1, 2]}, None])
def test_ev_refuses_what_is_not_over_parameters_and_literals(x):
    with pytest.raises(BuildError, match="cannot evaluate"):
        datagen.ev(x)


def test_a_bucket_is_an_s3_uri_with_a_bucket_and_its_keys_fall_under_its_prefix(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    with pytest.raises(BuildError, match="is s3://BUCKET"):
        datagen.Bucket("gs://b/p")
    with pytest.raises(BuildError, match="no bucket"):
        datagen.Bucket("s3:///p")
    b = datagen.Bucket("s3://bkt/pre/fix/")
    assert str(b) == "s3://bkt/pre/fix" and b.prefix == "pre/fix"
    assert b.key("/a/b/") == "pre/fix/a/b" and datagen.Bucket("s3://bkt").key("a") == "a"
    o = datagen.Obj(b, b.key("")) / "x.npy"
    assert str(o) == "s3://bkt/pre/fix/x.npy"


AST = {"datasets": {"d": {"pattern": "data/{id}.npy", "layout": "whole"},
                    "e": {"pattern": "data/{id}.bin", "layout": "whole"},
                    "o": {"pattern": "obj/{id}", "layout": "whole", "protocol": "s3"}},
       "namespaces": {"n": {"pattern": "out/{id}"}}}


def test_placement_puts_each_path_under_its_longest_placed_root_or_under_root(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    at = datagen.placement(AST, tmp_path, ["d=/fast", "e=/fast", "o=s3://bkt/p"])
    assert at("data/1.npy") == pathlib.Path("/fast/1.npy")
    assert at("data") == pathlib.Path("/fast")
    assert at("out/3") == tmp_path / "out/3"
    assert str(at("obj/2")) == "s3://bkt/p/2"


@pytest.mark.parametrize("given,match", [
    (["d"], "expected NAME=DIR"),
    (["zz=/x"], "has no dataset or namespace `zz`"),
    (["d=s3://bkt"], "its endpoint is a directory"),
    (["o=/x"], "its endpoint is s3://BUCKET"),
    (["n="], "no directory"),
    (["d=/x", "d=/x"], "given twice"),
    (["d=/x", "e=/y"], "shares root `data/`"),
    (["o=s3:///p"], "no bucket"),
    ([], "`o` is declared `protocol: s3` and has no object endpoint"),
])
def test_placement_refuses_an_endpoint_it_cannot_honour(given, match, monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    with pytest.raises(usage.UsageError, match=match):
        datagen.placement(AST, tmp_path, given)


def test_placement_refuses_a_posix_name_under_a_root_placed_in_an_object_store(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    ast = {"datasets": {"o": {"pattern": "{id}", "layout": "whole", "protocol": "s3"},
                        "d": {"pattern": "data/{id}", "layout": "whole"}}}
    with pytest.raises(usage.UsageError, match="`d` is a `posix` dataset or namespace under `o`"):
        datagen.placement(ast, tmp_path, ["o=s3://bkt"])


def test_a_job_refuses_an_inventory_and_a_count_below_zero(tmp_path):
    ds = {"pattern": "data/{id}.npy", "layout": "whole", "access": "map", "count": 4, "seed": 1,
          "size": {"fixed": 64}, "format": {"class": "tfrecord"}}
    ast = {"datasets": {"d": {**ds, "inventory": "list.txt"}}}
    with pytest.raises(BuildError, match="an inventory"):
        datagen.Job(ast, "d", {}, lambda rel: tmp_path / rel, 1, 1)
    ast = {"datasets": {"d": {**ds, "count": -1}}}
    with pytest.raises(BuildError, match="count -1"):
        datagen.Job(ast, "d", {}, lambda rel: tmp_path / rel, 1, 1)

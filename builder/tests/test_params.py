"""Parameter files: the committed sets fit their abstracts, `aeiou-params` writes and checks
sets, the value rules refuse what the runner refuses, and the safetensors table builder
reproduces the committed synthetic example."""
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
BUILDER = HERE.parent
ROOT = BUILDER.parent
RUNNER_BIN = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
needs_runner = pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
WORKLOADS = ROOT / "workloads"


def ast_path(name):
    """The committed AST `name`, wherever its mechanism lives under workloads/ (DESIGN_REVIEW.md §3.66)."""
    return next(WORKLOADS.rglob(f"{name}.ast.json"))
sys.path.insert(0, str(BUILDER))

from aeiou import emit, params  # noqa: E402
from aeiou.nodes import BuildError  # noqa: E402


def v2(values: dict) -> dict:
    """Values as the entries of a params_version 2 set, each a default (contract 0.11)."""
    return {k: {"default": v} for k, v in values.items()}


def _run(args, cwd=BUILDER):
    env = {**os.environ, "PYTHONPATH": str(BUILDER)}
    return subprocess.run([sys.executable, "-m", "aeiou.params", *map(str, args)], capture_output=True, text=True, cwd=str(cwd), env=env)


def _ast(name):
    ast = emit.load(ast_path(name))
    return ast, emit.sha256(ast)


def _mechanism(path):
    """The directory of the mechanism a file belongs to: the nearest one holding an AST."""
    return next(d for d in path.parents if any(d.glob("*.ast.json")))


SETS = sorted(WORKLOADS.rglob("*params.json"))


@pytest.mark.parametrize("path", SETS, ids=lambda p: str(p.relative_to(WORKLOADS)))
def test_committed_sets_fit_their_abstracts(path):
    pset = params.load(path)
    ast, sha = _ast(pset["abstract"])
    assert params.check(ast, pset, ast_sha256=sha, name=path.name) == []
    assert (_mechanism(path) / f"{pset['abstract']}.ast.json").exists(), "a parameter file sits under its abstract's mechanism"


def test_defaults_round_trip(tmp_path):
    ast, sha = _ast("file_per_sample")
    out = tmp_path / "d.params.json"
    r = _run(["defaults", ast_path("file_per_sample"), "-o", out, "--pin"])
    assert r.returncode == 0, r.stderr
    pset = params.load(out)
    assert pset["ast_sha256"] == sha
    # a required parameter stays required, a storage-reported one (hdr_read, inv_read) is the storage's
    assert pset["params"] == {k: {"default": p["default"]} if "default" in p else {"required": True}
                              for k, p in ast["params"].items() if k not in ("hdr_read", "inv_read")}
    assert pset["params"]["steps"] == {"required": True} and pset["params"]["walk"] == {"default": True}
    assert params.check(ast, pset, ast_sha256=sha) == []
    r = _run(["check", ast_path("file_per_sample"), out, ast_path("file_per_sample").parent / "params" / "smoke.params.json"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("ok   ") == 2


def test_value_rules():
    ast, sha = _ast("file_per_sample")
    base = {"params_version": 2, "abstract": "file_per_sample", "params": {}}
    assert params.check(ast, {**base, "abstract": "other"}) == ["params: for abstract `other`, not `file_per_sample`"]
    assert params.check(ast, {**base, "ast_sha256": "0" * 64}, ast_sha256=sha)[0].startswith("params: for AST 0000")
    assert params.check(ast, {**base, "params": v2({"nope": 1})}) == ["params: no parameter `nope` in `file_per_sample`"]
    assert params.check(ast, {**base, "params": v2({"gpus": 4})})[0].endswith("`gpus` is set by the runner (--replicas), not by a parameter file")
    assert "the default is a scalar, the value is an array" in params.check(ast, {**base, "params": v2({"inv_entry": [1]})})[0]
    assert "the default is a scalar, the value is a distribution" in params.check(ast, {**base, "params": v2({"inv_entry": {"const": 1}})})[0]
    assert "the kind is a scalar, the value is an array" in params.check(ast, {**base, "params": v2({"steps": [1]})})[0]     # required since 2026-10-22
    assert params.check(ast, {**base, "params": v2({"steps": 7, "walk": True, "hdr_read": 4096})}) == []
    ast, _ = _ast("safetensors_load")
    assert params.check(ast, {**base, "abstract": "safetensors_load", "params": v2({"off": [1, 2, 3]})}) == []      # arrays may change length
    assert "elements are a scalar" in params.check(ast, {**base, "abstract": "safetensors_load", "params": v2({"off": [1, [2]]})})[0]


@needs_runner
def test_an_integral_float_is_the_integer_its_default_is(tmp_path):
    """A value keeps its default's kind down to the number, as the runner has it (RC1 review):
    where the default is an integer, 3000.0 is 3000 (a divisor too: `files_per_directory`
    1300.0 was refused "not an integer" while `samples` 3000.0 went into the manifest as
    3000.0) and 20.7 is refused (the runner rounded it); an array's integer elements alike."""
    ast, _ = _ast("file_per_sample")
    base = {"params_version": 2, "abstract": "file_per_sample", "params": {}}
    assert params.check(ast, {**base, "params": v2({"samples": 3000.0, "files_per_directory": 1.3e3})}) == []
    assert params.check(ast, {**base, "params": v2({"samples": 20.7})}) == ["params: samples: the kind is an integer, the value 20.7 is not"]
    assert params.check(ast, {**base, "params": v2({"inv_entry": 20.7})}) == ["params: inv_entry: the default is an integer, the value 20.7 is not"]
    sast, _ = _ast("safetensors_load")
    sbase = {**base, "abstract": "safetensors_load"}
    assert params.check(sast, {**sbase, "params": v2({"off": [1, 2.0]})}) == []
    assert params.check(sast, {**sbase, "params": v2({"off": [1, 2.5]})}) == ["params: off[1]: the kind is an integer, the value 2.5 is not"]
    dast, _ = _ast("dcp_load")            # an array whose default holds integers (safetensors_load's `off` is required since 2026-10-23)
    dbase = {**base, "abstract": "dcp_load"}
    assert params.check(dast, {**dbase, "params": v2({"tail_back": [1, 2.0]})}) == []
    assert params.check(dast, {**dbase, "params": v2({"tail_back": [1, 2.5]})}) == ["params: tail_back[1]: the default is an integer, the value 2.5 is not"]
    # the runner takes and refuses the same files
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    for value, ok in ((3000.0, True), (20.7, False)):
        f = tmp_path / "f.params.json"
        job = {"batch": 32, "workers": 8, "prefetch": 2, "step_time": 105_000_000, "sample_median": 112_640}   # required since 2026-10-22
        f.write_text(json.dumps({**base, "params": v2({**job, "samples": value, "files_per_directory": 1300.0})}))
        r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(ast_path("file_per_sample")), "--params-file", str(f), "--param", "steps=1"],
                           capture_output=True, text=True, cwd=str(tmp_path))
        assert (r.returncode == 0) == ok, r.stderr
        assert ok or "samples: the kind is an integer, the value 20.7 is not" in r.stderr, r.stderr


def test_an_integer_given_for_a_float_is_that_float():
    """As the runner has it (`eval::keep_number`): `1` and `1.0` are one value (RC4)."""
    for decl, v, want in (({"default": 0.5}, 1, 1.0), ({"kind": "float"}, 2, 2.0), ({"default": [0.5]}, [1, 2.5], [1.0, 2.5]),
                          ({"kind": "array", "items": "float"}, [3], [3.0]), ({"default": 4}, 3.0, 3)):
        got, errors = params.keep_number("x", decl, v)
        assert (json.dumps(got), errors) == (json.dumps(want), []), decl
    # a truth value is no number, and is refused by the parameter's name
    assert params.keep_number("x", {"default": 0.5}, True)[1] == ["x: the default is a number, the value true is not"]


def test_an_array_default_with_a_fraction_is_of_floats():
    """As the runner has it (`ast::one_kind`): wherever the fraction stands, not by the first element (RC4)."""
    for default in ([1, 2.5], [0.5, 1]):
        got, errors = params.keep_number("w", {"default": default}, [1.5, 2])
        assert (json.dumps(got), errors) == ("[1.5, 2.0]", []), default
    assert params.keep_number("w", {"default": [1, 2]}, [1, 2.5])[1] == ["w[1]: the default is an integer, the value 2.5 is not"]
    assert params.keep_number("w", {"default": [1, 2.5]}, [4, "a"])[1] == ['w[1]: the default is a number, the value "a" is not: give digits alone, with no unit or suffix']


@needs_runner
def test_both_checkers_have_a_mixed_array_defaults_elements_of_one_kind():
    ast = {"ast": "0.36", "name": "t", "params": {"w": {"default": [1, 2.5]}},
           "actors": {"gpu": {"body": [{"cond": {"if": {"elem": {"array": "w", "index": 0}}, "then": []}}]}}}
    from test_checkers import RUNNER, check
    want = "expected a condition, got a float (V27)"
    assert any(want in e for e in check.Check(ast, "t").run())
    r = subprocess.run([str(RUNNER), "check", "/dev/stdin"], input=json.dumps(ast), capture_output=True, text=True)
    assert want in r.stdout + r.stderr, r.stdout + r.stderr


def test_given_values_are_judged_as_the_runner_judges_them(tmp_path):
    """Past their kinds, the runner judges given values again (V3, `validate::check_given`; V23,
    `eval::bind_pattern`): `check` refuses what `aeiou dry-run --params-file` refuses."""
    ast, sha = _ast("file_per_sample")
    base = {"params_version": 2, "abstract": "file_per_sample", "params": {}}
    # a fractional value for an integer default is refused before the pattern sees it (RC1 review)
    errs = params.check(ast, {**base, "params": v2({"files_per_directory": 2.5})})
    assert errs == ["params: files_per_directory: the default is an integer, the value 2.5 is not"]
    assert params.check(ast, {**base, "params": v2({"files_per_directory": True})}) == [
        "params: files_per_directory: the default is an integer, the value true is not"]
    assert params.check(ast, {**base, "params": v2({"files_per_directory": 0})})[0].endswith(
        "`div files_per_directory` is 0: it needs a positive divisor")
    assert params.check(ast, {**base, "params": v2({"files_per_directory": 7})}) == []
    # V3: a reuse distance whose given arm reaches 0 makes `x @ r - reuse` name the binding being defined
    ast, sha = _ast("lmcache_shared_fs")
    reuse = {"mixture": [{"weight": 0.15, "dist": None}, {"weight": 0.85, "dist": {"const": 0}}]}
    errs = params.check(ast, {**base, "abstract": "lmcache_shared_fs", "params": v2({"reuse": reuse})})
    assert errs and all(e.startswith("params: invalid with the parameters given: lmcache_shared_fs: actors/") for e in errs)
    assert any("`kind @` names a binding of this loop body, so its index must be" in e and "provably >= 1" in e for e in errs)
    # the distance its defaults held until 2026-10-23 (required since; its unsettled case chat-64-slots)
    old = {"mixture": [{"weight": 0.15, "dist": None}, {"weight": 0.85, "dist": {"const": 40}}]}
    assert params.check(ast, {**base, "abstract": "lmcache_shared_fs", "params": v2({"reuse": old})}) == []
    # and the command says so, exit 1
    f = tmp_path / "reuse.params.json"
    f.write_text(json.dumps({**base, "abstract": "lmcache_shared_fs", "params": v2({"reuse": reuse})}))
    r = _run(["check", ast_path("lmcache_shared_fs"), f])
    assert r.returncode == 1 and r.stdout.startswith("FAIL reuse.params.json") and "`kind @`" in r.stdout


def test_schema_rejects_malformed_files(tmp_path):
    f = tmp_path / "x.params.json"
    f.write_text(json.dumps({"params_version": 2, "abstract": "a", "params": v2({}), "extra": 1}))
    with pytest.raises(BuildError, match="extra"):
        params.load(f)
    f.write_text(json.dumps({"params_version": 3, "abstract": "a", "params": v2({})}))
    with pytest.raises(BuildError):
        params.load(f)
    f.write_text(json.dumps({"params_version": 2, "abstract": "a", "params": v2({"Bad-Name": 1})}))
    with pytest.raises(BuildError):
        params.load(f)
    f.write_text("{not json")
    with pytest.raises(BuildError):
        params.load(f)


# ---- safetensors ----

def make_synthetic_model(d: pathlib.Path) -> list:
    """Two safetensors shards of a two-layer Llama-shaped model (hidden 64, intermediate 128,
    vocab 256, F16), with real headers and zero data. The committed example set was made from
    these files."""
    h, i, v = 64, 128, 256
    layer = lambda n: [  # noqa: E731
        (f"model.layers.{n}.input_layernorm.weight", [h]),
        (f"model.layers.{n}.mlp.down_proj.weight", [h, i]),
        (f"model.layers.{n}.mlp.gate_proj.weight", [i, h]),
        (f"model.layers.{n}.mlp.up_proj.weight", [i, h]),
        (f"model.layers.{n}.post_attention_layernorm.weight", [h]),
        (f"model.layers.{n}.self_attn.k_proj.weight", [h // 4, h]),
        (f"model.layers.{n}.self_attn.o_proj.weight", [h, h]),
        (f"model.layers.{n}.self_attn.q_proj.weight", [h, h]),
        (f"model.layers.{n}.self_attn.v_proj.weight", [h // 4, h]),
    ]
    shards = [[("model.embed_tokens.weight", [v, h])] + layer(0),
              layer(1) + [("model.norm.weight", [h]), ("lm_head.weight", [v, h])]]
    paths = []
    for s, tensors in enumerate(shards):
        header, off = {"__metadata__": {"format": "pt"}}, 0
        for name, shape in sorted(tensors):
            n = 2
            for x in shape:
                n *= x
            header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [off, off + n]}
            off += n
        hj = json.dumps(header, separators=(",", ":")).encode()
        hj += b" " * (-len(hj) % 8)
        p = d / f"model-{s + 1:05}-of-00002.safetensors"
        p.write_bytes(len(hj).to_bytes(8, "little") + hj + bytes(off))
        paths.append(p)
    return paths


def test_safetensors_table_matches_committed(tmp_path):
    shards = make_synthetic_model(tmp_path)
    out = tmp_path / "m.params.json"
    r = _run(["safetensors", ast_path("safetensors_load"), *shards, "-o", out, "--tp", "8",
              "--doc", "x"])
    assert r.returncode == 0, r.stderr
    made = params.load(out)
    committed = params.load(ast_path("safetensors_load").parent / "params" / "synthetic.params.json")
    assert "ast_sha256" not in made
    pinned = tmp_path / "p.params.json"
    assert _run(["safetensors", ast_path("safetensors_load"), *shards, "-o", pinned, "--tp", "8", "--pin"]).returncode == 0
    assert params.load(pinned)["ast_sha256"] == _ast("safetensors_load")[1]
    assert made["params"] == committed["params"], \
        "regenerate with: aeiou-params safetensors ../workloads/model-loading/safetensors-load/safetensors_load.ast.json <the fixture's shards> -o ../workloads/model-loading/safetensors-load/params/synthetic.params.json"
    t = params.values_of(made)
    assert t["shards"] == 2 and len(t["hdr_len"]) == 2 and t["tp"] == 8
    assert len(t["shard"]) == 21 and set(t["split"]) == {"column", "row", "full"}
    # a row-parallel tensor is one piece per row of the input dimension; a replicated one is read whole
    k = t["shard"].index(0)
    for s, nb, split, rows, rb in zip(t["shard"], t["bytes"], t["split"], t["rows"], t["row_bytes"]):
        assert rows * rb == nb
        assert (rows == 1) == (split != "row")
    assert all(off >= 8 + t["hdr_len"][s] for off, s in zip(t["off"], t["shard"]))
    assert t["shard_bytes"] == max(p.stat().st_size for p in shards)


def f32_shard(path, tensors):
    """A safetensors file of these (name, shape) F32 tensors, all zero."""
    header, off = {}, 0
    for name, shape in tensors:
        n = 4
        for x in shape:
            n *= x
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + n]}
        off += n
    hj = json.dumps(header).encode()
    path.write_bytes(len(hj).to_bytes(8, "little") + hj + bytes(off))
    return path


def test_safetensors_refuses_a_tensor_the_tp_degree_does_not_divide(tmp_path):
    """An engine gives every rank an equal part, so a table is not made at a degree that does not divide a split
    dimension: refused, each such tensor named with its dimension, and written at a degree that divides. The reason is
    the engine's, not bytes left unread: since RC3 the abstract's ranks read all of an uneven tensor between them."""
    out = tmp_path / "s.params.json"

    def run(tensors, tp):
        out.unlink(missing_ok=True)
        return _run(["safetensors", ast_path("safetensors_load"), f32_shard(tmp_path / "s.safetensors", tensors), "-o", out, "--tp", tp])

    odd = [("model.layers.0.self_attn.q_proj.weight", [50257, 8]), ("model.layers.0.self_attn.o_proj.weight", [4, 25]), ("model.norm.weight", [25])]
    r = run(odd, "8")
    assert r.returncode == 1 and not out.exists(), r.stdout + r.stderr
    assert "model.layers.0.self_attn.q_proj.weight: 50257 rows" in r.stderr and "model.layers.0.self_attn.o_proj.weight: 25 columns" in r.stderr
    assert "--tp 8" in r.stderr and "model.norm" not in r.stderr           # a replicated tensor is read whole
    assert "an engine gives every rank an equal part" in r.stderr and "no rank would read" not in r.stderr, r.stderr
    assert run(odd, "1").returncode == 0
    # rows that do not divide though their bytes do: 12 rows of 2 F32 at tp 8 are 12 bytes a slice, a row and a half
    assert run([("model.layers.0.mlp.up_proj.weight", [12, 2])], "8").returncode == 1
    assert run([("lm_head.weight", [16, 3]), ("model.layers.0.mlp.down_proj.weight", [3, 16])], "8").returncode == 0


def test_safetensors_takes_every_dtype(tmp_path):
    """A tensor's bytes are its data_offsets', whatever its dtype: a file with C64, AMD's FP8, the MX scales, or a dtype newer
    than this program was refused (RC11). A dtype narrower than a byte has a table where every rank's part is whole bytes."""
    f, out = tmp_path / "s.safetensors", tmp_path / "s.params.json"

    def run(dtype, bits, shape, tp, name="up_proj"):
        out.unlink(missing_ok=True)
        n = math.prod(shape) * bits // 8
        header = json.dumps({f"model.layers.0.mlp.{name}.weight": {"dtype": dtype, "shape": shape, "data_offsets": [0, n]}}).encode()
        f.write_bytes(len(header).to_bytes(8, "little") + header + bytes(n))
        r = _run(["safetensors", ast_path("safetensors_load"), f, "-o", out, "--tp", tp])
        assert (r.returncode == 0) == out.exists(), r.stdout + r.stderr
        return params.values_of(params.load(out)) if out.exists() else r.stderr

    for dtype, bits in (("C64", 64), ("F8_E4M3FNUZ", 8), ("F8_E5M2FNUZ", 8), ("F8_E8M0", 8), ("F4", 4), ("NEWER", 16)):
        t = run(dtype, bits, [8, 16], "8")
        assert t["bytes"] == [16 * bits] and t["split"] == ["column"], (dtype, t)
        t = run(dtype, bits, [8, 16], "8", "down_proj")
        assert t["rows"] == [8] and t["row_bytes"] == [2 * bits], (dtype, t)
    assert "8 columns, 4 bytes" in run("F4", 4, [8, 8], "8", "down_proj")         # half a byte a rank
    assert "8 columns, 4 bytes" in run("F4", 4, [8], "8")                         # the same of a tensor of one dimension, split by column


def test_safetensors_takes_a_tensor_of_no_rows(tmp_path):
    """torch.zeros(0, 8) is saved and loaded, and was refused at any --tp, "0 bytes do not divide into 0 rows" (RC11): it has a
    table whatever its split. Bytes in no rows are still refused."""
    f, out = tmp_path / "s.safetensors", tmp_path / "s.params.json"
    real = [("model.layers.0.mlp.up_proj.weight", [16, 8]), ("model.norm.weight", [8])]
    none = [("model.layers.1.input.weight", [0, 8]), ("model.layers.1.mlp.up_proj.weight", [0, 8]), ("model.layers.1.mlp.down_proj.weight", [0, 8]),
            ("model.embed_tokens.weight", [0, 8])]
    for tp in ("1", "4"):
        r = _run(["safetensors", ast_path("safetensors_load"), f32_shard(f, real[:1] + none + real[1:]), "-o", out, "--tp", tp])
        assert r.returncode == 0 and not r.stderr, r.stderr
        t = params.values_of(params.load(out))
        assert t["bytes"] == [512, 0, 0, 0, 0, 32] and t["split"] == ["column", "full", "column", "row", "column", "full"]
        assert t["rows"] == [1, 1, 1, 0, 1, 1] and t["row_bytes"] == t["bytes"]
        assert _run(["check", ast_path("safetensors_load"), out]).returncode == 0
    header = json.dumps({"model.norm.weight": {"dtype": "F32", "shape": [0, 8], "data_offsets": [0, 32]}}).encode()
    f.write_bytes(len(header).to_bytes(8, "little") + header + bytes(32))
    r = _run(["safetensors", ast_path("safetensors_load"), f, "-o", out])
    assert r.returncode == 1 and "32 bytes do not divide into 0 rows" in r.stderr, r.stderr


def test_safetensors_takes_a_vocabulary_the_tp_degree_does_not_divide(tmp_path):
    """vLLM pads the vocabulary's rows to a multiple of 64 and its last ranks read fewer, so a model of 32,001 tokens is
    served at tp 2 (vocab_parallel_embedding.py); the table was refused (RC10). Written, and said on stderr with the
    engine's shares; any other tensor, and a degree the padded rows do not divide by, are refused as before."""
    out = tmp_path / "s.params.json"

    def run(tensors, tp, *more):
        out.unlink(missing_ok=True)
        return _run(["safetensors", ast_path("safetensors_load"), f32_shard(tmp_path / "s.safetensors", tensors), "-o", out, "--tp", tp, *more])

    q = ("model.layers.0.self_attn.q_proj.weight", [64, 8])
    for name in ("model.embed_tokens.weight", "lm_head.weight", "language_model.model.embed_tokens.weight", "language_model.lm_head.weight"):
        r = run([(name, [32001, 8]), q], "2")
        assert r.returncode == 0, r.stderr
        assert f"{name}: 32001 rows, 1 rank(s) of 16032, 1 of 15969" in r.stderr and "q_proj" not in r.stderr, r.stderr
        t = params.values_of(params.load(out))
        assert t["split"] == ["column", "column"] and t["bytes"][0] == 32001 * 32 and t["tp"] == 2
    r = run([("lm_head.weight", [260, 8])], "8")                                # 320 padded, 40 a rank: the last is all padding
    assert r.returncode == 0 and "260 rows, 6 rank(s) of 40, 1 of 20, 1 of 0" in r.stderr, r.stderr
    r = run([("lm_head.weight", [100, 8])], "2")                                # an even 50 each here, 64 and 36 there
    assert r.returncode == 0 and "100 rows, 1 rank(s) of 64, 1 of 36" in r.stderr, r.stderr
    for tensors, tp in [([("lm_head.weight", [32000, 8]), q], "2"), ([("lm_head.weight", [32001, 8])], "1")]:
        r = run(tensors, tp)
        assert r.returncode == 0 and not r.stderr, r.stderr
    r = run([("transformer.wte.weight", [50257, 8])], "2", "--column", r"wte\.weight$")
    assert r.returncode == 0 and "50257 rows, 1 rank(s) of 25152, 1 of 25105" in r.stderr, r.stderr
    r = run([("output.weight", [32001, 8])], "2", "--column", r"output\.weight$")  # Mistral's LM head, by its whole name
    assert r.returncode == 0 and "output.weight: 32001 rows, 1 rank(s) of 16032, 1 of 15969" in r.stderr, r.stderr
    r = run([("layers.0.output.weight", [32001, 8])], "2", "--column", r"output\.weight$")
    assert r.returncode == 1 and "layers.0.output.weight: 32001 rows" in r.stderr, r.stderr
    for name, shape, tp, more in [("lm_head.weight", [32001, 8], "5", ()),           # 32,064 padded: vLLM asserts
                                  ("model.layers.0.self_attn.q_proj.weight", [65, 8], "2", ()),
                                  ("model.text_lm_head.weight", [65, 8], "2", ()),
                                  ("lm_head.weight", [65], "2", ("--row", "lm_head")),
                                  ("model.layers.0.mlp.experts.weight", [65, 8], "2", ("--column", "experts"))]:
        r = run([("lm_head.weight", [32001, 8]), (name, shape)] if name != "lm_head.weight" else [(name, shape)], tp, *more)
        assert r.returncode == 1 and not out.exists() and name in r.stderr, (name, r.stdout + r.stderr)


def test_safetensors_does_not_take_a_speech_decoder_s_embedding_for_a_split_vocabulary(tmp_path):
    """Whisper's decoder.embed_tokens is an nn.Embedding in vLLM, whole on every rank; OPT's, of the same name, is split. Told
    by the encoder beside the decoder: refused where --tp does not divide its rows, and said where it does (RC10)."""
    out = tmp_path / "s.params.json"

    def run(tensors, *more):
        out.unlink(missing_ok=True)
        return _run(["safetensors", ast_path("safetensors_load"), *[f32_shard(tmp_path / f"{i}.safetensors", [t]) for i, t in enumerate(tensors)], "-o", out, "--tp", "2", *more])

    def embed(rows, pre="model."):
        return (f"{pre}decoder.embed_tokens.weight", [rows, 8])

    encoder, q = ("model.encoder.layers.0.self_attn.q_proj.weight", [64, 8]), ("model.decoder.layers.0.self_attn.q_proj.weight", [64, 8])
    r = run([embed(51865), q, encoder])
    assert r.returncode == 1 and not out.exists() and "model.decoder.embed_tokens.weight: 51865 rows" in r.stderr and "--column and --row that leave them replicated" in r.stderr, r.stderr
    r = run([embed(51866), q, encoder])
    assert r.returncode == 0 and "vLLM reads model.decoder.embed_tokens.weight whole on every rank" in r.stderr and "same bytes" not in r.stderr, r.stderr
    for rows in (51865, 51866):
        r = run([embed(rows), q, encoder], "--column", r"(q_proj|k_proj|v_proj)\.weight$")
        assert r.returncode == 0 and not r.stderr and params.values_of(params.load(out))["split"] == ["full", "column", "column"], r.stderr
    r = run([("audio_tower.embed_tokens.weight", [65, 8]), q])                   # FunAudioChat's, with no encoder beside it
    assert r.returncode == 1 and "audio_tower.embed_tokens.weight: 65 rows" in r.stderr, r.stderr
    # OPT, alone and under BLIP-2, whose vision model has an encoder of its own
    for pre, other in (("model.", q), ("language_model.model.", ("vision_model.encoder.layers.0.self_attn.q_proj.weight", [64, 8]))):
        r = run([embed(50265, pre), other])
        assert r.returncode == 0 and "50265 rows, 1 rank(s) of 25152, 1 of 25113" in r.stderr, r.stderr


def test_safetensors_refuses_a_model_given_twice(tmp_path):
    """Mistral's repositories hold consolidated.safetensors beside the sharded files, the same tensors under other names:
    `DIR/*.safetensors` planned every byte twice, without a word (RC10). Refused, since loaders differ in which they read;
    a file the index does not name that holds other tensors is counted as before, and said."""
    d, out = tmp_path / "a model", tmp_path / "s.params.json"
    d.mkdir()
    layer = lambda n: [(f"model.layers.{n}.self_attn.q_proj.weight", [64, 64]), (f"model.layers.{n}.mlp.down_proj.weight", [64, 128])]  # noqa: E731
    parts = [[("model.embed_tokens.weight", [256, 64])] + layer(0), layer(1) + [("lm_head.weight", [256, 64])]]
    shards = [f32_shard(d / f"model-{i + 1:05}-of-00002.safetensors", p) for i, p in enumerate(parts)]
    other = {"model.embed_tokens": "tok_embeddings", "lm_head": "output", "model.layers": "layers", "self_attn.q_proj": "attention.wq", "mlp.down_proj": "feed_forward.w2"}

    def renamed(name):
        for a, b in other.items():
            name = name.replace(a, b)
        return name
    whole = f32_shard(d / "consolidated.safetensors", [(renamed(n), s) for p in parts for n, s in p])
    extra = f32_shard(d / "mtp.safetensors", [("model.layers.2.embed_tokens.weight", [256, 64])] + layer(2))
    index = d / "model.safetensors.index.json"

    def run(*files):
        out.unlink(missing_ok=True)
        return _run(["safetensors", ast_path("safetensors_load"), *files, "-o", out, "--tp", "2"])

    def twice(r, name="consolidated.safetensors"):
        assert r.returncode == 1 and not out.exists(), r.stdout + r.stderr
        assert f"{name} and model-00001-of-00002.safetensors" in r.stderr and "twice" in r.stderr, r.stderr

    def once(r, n):
        assert r.returncode == 0 and not r.stderr and len(params.values_of(params.load(out))["shard"]) == n, r.stdout + r.stderr

    twice(run(whole, *shards))                                                  # no index: by the name
    small = f32_shard(d / "consolidated-extra.safetensors", [("x.weight", [8, 8])])
    r = run(*shards, small)
    assert r.returncode == 0 and "consolidated-extra.safetensors beside model-00001-of-00002.safetensors and 1 more" in r.stderr, r.stderr
    index.write_text(json.dumps({"weight_map": {n: s.name for s, p in zip(shards, parts) for n, _ in p}}))
    r = run(whole, *shards)
    twice(r)
    once(run(*shards), 6)
    # consolidated alone has Mistral's names, which the defaults do not match: said, with the options that do, as typed
    bare = run(whole)
    assert bare.returncode == 0 and "read 100.0 % of" in bare.stderr and "for Mistral's names" in bare.stderr, bare.stderr
    split = params.values_of(params.load(out))["split"]
    assert set(split) == {"full"}
    for said in (r.stderr, bare.stderr):
        typed = re.search(r"--column '[^']*' --row '[^']*'", said)[0]
        r = run(whole, *shlex.split(typed))                                     # wq is still whole, rightly: said, without the options
        assert r.returncode == 0 and "attention.wq.weight the largest" in r.stderr and "--column '" not in r.stderr, r.stderr
        assert params.values_of(params.load(out))["split"] == ["column", "full", "row", "full", "row", "column"]     # wq whole: vLLM permutes it before the slice
    once(run(shards[0]), 3)
    single = f32_shard(d / "model.safetensors", [t for p in parts for t in p])
    r = run(*shards, single)
    twice(r, "model.safetensors")
    assert "consolidated" not in r.stderr
    # an extra layer of the shapes of the one shard given is no copy: the names are there to read
    for given, n in ((shards, 9), (shards[:1], 6)):
        r = run(*given, extra)
        assert r.returncode == 0 and "does not name mtp.safetensors" in r.stderr, r.stderr
        assert len(params.values_of(params.load(out))["shard"]) == n
    for text in ("{", "[]", '{"weight_map": []}'):                                # an index that says nothing
        index.write_text(text)
        once(run(*shards), 6)
        twice(run(*shards, whole))


def test_safetensors_says_what_every_rank_is_planned_to_read_whole(tmp_path):
    """Mixtral's experts match neither default regex, so every rank was planned to read 86 % of its weight matrices whole where
    vLLM's read 0.1 %, and nothing said so (RC10). Said at a tenth of the bytes or more, the vocabulary's aside, with the
    largest such tensor, and with the man page's options no more."""
    out = tmp_path / "s.params.json"

    def run(tensors, *more):
        return _run(["safetensors", ast_path("safetensors_load"), f32_shard(tmp_path / "s.safetensors", tensors), "-o", out, "--tp", "2", *more])

    attn = [(f"model.layers.0.self_attn.{x}_proj.weight", [64, 64]) for x in "qkvo"]
    vocab = [("model.embed_tokens.weight", [256, 64]), ("model.norm.weight", [64]), ("lm_head.weight", [256, 64])]
    mixtral = attn + vocab + [("model.layers.0.block_sparse_moe.gate.weight", [8, 64])] + [
        (f"model.layers.0.block_sparse_moe.experts.{e}.{w}.weight", s) for e in range(8) for w, s in (("w1", [128, 64]), ("w2", [64, 128]), ("w3", [128, 64]))]
    opt = [(f"model.decoder.layers.0.{n}", s) for n, s in [(f"self_attn.{x}_proj.weight", [64, 64]) for x in ("q", "k", "v", "out")] + [
        ("self_attn.q_proj.bias", [64]), ("fc1.weight", [256, 64]), ("fc1.bias", [256]), ("fc2.weight", [64, 256]), ("fc2.bias", [64])]] + [("model.decoder.embed_tokens.weight", [256, 64])]
    gpt2 = [("transformer.wte.weight", [256, 64]), ("transformer.h.0.attn.c_attn.weight", [64, 192]), ("transformer.h.0.ln_1.weight", [64])]
    gptq = vocab + [("model.layers.0.self_attn.q_proj.qweight", [64, 8])]
    for tensors, share, largest in [(mixtral, "92.3", "experts.7.w3.weight"), (opt, "75.0", "fc2.weight"), (gpt2, "100.0", "c_attn.weight"), (gptq, "100.0", "q_proj.qweight"),
                                    (attn + [("x.weight", [64, 32])], "11.1", "x.weight")]:
        r = run(tensors)
        assert r.returncode == 0 and len(r.stderr.splitlines()) == 1, r.stderr
        assert f"every rank is planned to read {share} % of the weight matrices' bytes whole" in r.stderr and f"{largest} the largest" in r.stderr, r.stderr
        assert "Mistral" not in r.stderr                                        # its options are for its names
        r = run(tensors, "--tp", "1")
        assert r.returncode == 0 and not r.stderr, r.stderr
    for tensors in (attn + vocab, vocab, attn + [("x.weight", [64, 28])], [("model.norm.weight", [64])]):
        r = run(tensors)
        assert r.returncode == 0 and not r.stderr, r.stderr
    page = (ROOT / "man" / "aeiou-params.1.md").read_text(encoding="utf-8")
    for tensors, model in ((mixtral, "Mixtral"), (opt, "OPT")):
        r = run(tensors, *shlex.split(re.search(rf"{model}: `(--column '[^']*' --row '[^']*')`", page)[1]))
        assert r.returncode == 0 and not r.stderr, r.stderr
        whole = [n for (n, _), cut in zip(tensors, params.values_of(params.load(out))["split"]) if cut == "full"]
        assert whole == (["model.norm.weight", "model.layers.0.block_sparse_moe.gate.weight"] if model == "Mixtral" else ["model.decoder.layers.0.fc2.bias"])


def test_shards_that_hold_no_tensor_are_refused(tmp_path):
    """A header of metadata alone is a valid file and no table: the arrays would be empty, which nothing can index."""
    f, header = tmp_path / "empty.safetensors", b'{"__metadata__":{"format":"pt"}}'
    f.write_bytes(len(header).to_bytes(8, "little") + header)
    out = tmp_path / "e.params.json"
    r = _run(["safetensors", ast_path("safetensors_load"), f, "-o", out])
    assert r.returncode == 1 and "no tensors found" in r.stderr and not out.exists(), r.stdout + r.stderr


def test_safetensors_hashes_a_shard_without_holding_it(tmp_path):
    """transformers 5 saves a model in shards of up to 50 GB; the table needs the header alone, and the shard's hash was made
    of the whole file in memory: a MemoryError, and no table (RC9). A sparse 1.5 GB shard under 1 GB of address space."""
    import hashlib
    header = json.dumps({"model.norm.weight": {"dtype": "U8", "shape": [3 << 29], "data_offsets": [0, 3 << 29]}}).encode()
    f, out = tmp_path / "big.safetensors", tmp_path / "big.params.json"
    with open(f, "wb") as h:
        h.write(len(header).to_bytes(8, "little") + header)
        h.truncate(8 + len(header) + (3 << 29))
    r = subprocess.run(["bash", "-c", 'ulimit -v 1000000; exec "$@"', "-", sys.executable, "-m", "aeiou.params", "safetensors", str(ast_path("safetensors_load")),
                        str(f), "-o", str(out)], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "builder")})
    assert r.returncode == 0, r.stdout + r.stderr
    with open(f, "rb") as h:
        assert params.load(out)["provenance"]["shards"] == [{"file": f.name, "sha256": hashlib.file_digest(h, "sha256").hexdigest()}]


# ---- npz ----

def test_npz_framing_is_read_from_real_archives_and_compared_with_the_abstract(tmp_path):
    """`aeiou-params npz`: the two archive numbers `npy_per_sample` takes as parameters,
    read from files. The traced writer's archives give the defaults; another set of members
    gives a larger number, which is reported and can be written as a parameter file; archives
    that disagree, a compressed member, and a member that is not first are refused."""
    np = pytest.importorskip("numpy")
    ast = ast_path("npy_per_sample")
    x = np.zeros((128, 128, 70), np.uint8)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, x=x, y=np.array([0]))
    np.savez(b, x=np.zeros((128, 128, 90), np.uint8), y=np.array([0]))
    r = _run(["npz", ast, a, b])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "framing 498, cd_len 102" in r.stdout and "defaults describe" in r.stdout and r.stderr == ""

    # another writer: a third member and longer names
    c = tmp_path / "c.npz"
    np.savez(c, x=x, label=np.array([0]), spacing=np.array([1.0, 1.0, 2.5]))
    r = _run(["npz", ast, c])
    assert r.returncode == 1 and "DIFFERS framing: the abstract's default is 498" in r.stdout, r.stdout + r.stderr
    got = params.npz_framing(c)
    assert got["framing"] > 498 and got["cd_len"] > 102 and got["framing"] == c.stat().st_size - x.nbytes
    out = tmp_path / "c.params.json"
    r = _run(["npz", ast, c, "-o", out])
    assert r.returncode == 0, r.stdout + r.stderr
    assert params.values_of(params.load(out)) == {"framing": got["framing"], "cd_len": got["cd_len"]}
    assert "ast_sha256" not in params.load(out)
    assert _run(["npz", ast, c, "-o", out, "--pin"]).returncode == 0
    assert params.load(out)["ast_sha256"] == _ast("npy_per_sample")[1]
    assert _run(["check", ast, out]).returncode == 0

    r = _run(["npz", ast, a, c])
    assert r.returncode == 1 and "differs between the archives" in r.stderr
    z = tmp_path / "z.npz"
    np.savez_compressed(z, x=x, y=np.array([0]))
    r = _run(["npz", ast, z])
    assert r.returncode == 1 and "compressed" in r.stderr
    s = tmp_path / "s.npz"
    np.savez(s, y=np.array([0]), x=x)
    r = _run(["npz", ast, s])
    assert r.returncode == 1 and "not the first member" in r.stderr
    big, small = np.zeros((128, 128, 128), np.uint8), np.zeros(15_000, np.uint8)       # under a hundredth of the archive: nothing to say
    m = tmp_path / "m.npz"
    np.savez(m, x=big, y=small)
    r = _run(["npz", ast, m, "-o", tmp_path / "m.params.json"])
    assert r.returncode == 0 and r.stderr == "", r.stdout + r.stderr


@needs_runner
def test_npz_says_that_archives_are_smaller_than_any_sample_the_abstract_plans(tmp_path):
    """`npy_per_sample` gives a sample no less than its size's `min`; the tool said that the defaults describe archives a
    twentieth of that, and the plan read the `min` for each (RC9). The `min` is the abstract's: another's, or none, is followed."""
    np = pytest.importorskip("numpy")
    ast = ast_path("npy_per_sample")
    sizes = []
    for i, n in enumerate((50_000, 70_000, 1_500_000)):
        np.savez(tmp_path / f"{i}.npz", x=np.zeros(n, np.uint8), y=np.array([0]))
        sizes.append((tmp_path / f"{i}.npz").stat().st_size)
    files, out = [tmp_path / f"{i}.npz" for i in range(3)], tmp_path / "o.params.json"
    r = _run(["npz", ast, *files, "-o", out])
    assert r.returncode == 0 and "defaults describe" not in r.stdout and "framing and cd_len are the abstract's defaults" in r.stdout, r.stdout + r.stderr
    assert f"2 of the 3 archives are smaller than 1,048,576 bytes ({sum(sizes[:2]) // 2:,} on average)" in r.stderr and r.stderr.count("\n") == 1, r.stderr
    d = subprocess.run([str(RUNNER_BIN), "dry-run", str(ast), "--params-file", str(out), "--replicas", "1", "--st-blksize", "4096", "--gpu", "0",
                        *(a for k, v in {"samples": 1, "batch": 1, "steps": 1, "workers": 1, "prefetch": 1, "step_time": 0, "walk": "false",
                                         "sample_mean": sizes[0], "sample_sd": 0}.items() for a in ("--param", f"{k}={v}"))], capture_output=True, text=True)
    assert d.returncode == 0, d.stderr
    assert sum(int(n) for n in re.findall(r"\bread \S+\.npz .*-> (\d+)$", d.stdout, re.M)) >= 1 << 20      # what the message says of a 50 KB sample
    doc = json.loads(pathlib.Path(ast).read_text())
    size, other = doc["datasets"]["train"]["size"]["normal"], tmp_path / "other.ast.json"
    size["min"] = 60_000
    other.write_text(json.dumps(doc))
    r = _run(["npz", other, *files])
    assert r.returncode == 0 and f"1 of the 3 archives are smaller than 60,000 bytes ({sizes[0]:,} on average)" in r.stderr, r.stdout + r.stderr
    for clamp in ({}, {"min": {"param": "framing"}}):                # none, or one this tool does not work out: as before
        size.pop("min", None)
        size.update(clamp)
        other.write_text(json.dumps(doc))
        r = _run(["npz", other, *files])
        assert r.returncode == 0 and "defaults describe" in r.stdout and r.stderr == "", r.stdout + r.stderr
    assert _run(["npz", ast_path("safetensors_load"), files[0]]).returncode == 1     # sizes that are no distribution: no traceback
    assert "Traceback" not in _run(["npz", ast_path("faiss_ivf_ondisk"), files[0]]).stderr


@needs_runner
def test_npz_says_what_lies_past_the_member_and_writes_the_parameters(tmp_path):
    """A mask beside its image: a loader of both reads the archive to its end, as `npy_per_sample` does, and a loader of
    the image alone stops at the image's; the archive cannot say which, so the tool says what the plan holds (RC8).
    NumPy's reads are counted under `open`'s BufferedReader at 1 MiB, both ways, against the dry run of the file written."""
    import io
    np = pytest.importorskip("numpy")
    ast = ast_path("npy_per_sample")
    m, out = tmp_path / "m.npz", tmp_path / "m.params.json"
    np.savez(m, x=np.zeros((96, 96, 96), np.float32), mask=np.zeros((96, 96, 96), np.float32), spacing=np.zeros(3))
    r = _run(["npz", ast, m, "-o", out])
    size = m.stat().st_size
    assert r.returncode == 0 and out.exists(), r.stdout + r.stderr
    assert re.search(rf"3,53\d,\d+ of the {size:,} bytes of m\.npz lie past `x\.npy` \(mask\.npy 3,539,072 bytes, spacing\.npy 152 bytes\)", r.stderr), r.stderr
    assert "loads those members too" in r.stderr and "`x` alone" in r.stderr

    class Raw(io.FileIO):
        got = 0

        def readinto(self, b):
            n = super().readinto(b)
            self.got += n
            return n

    def load(*names):
        raw = Raw(m)
        d = np.load(io.BufferedReader(raw, 1 << 20))
        for k in names:
            d[k]
        return raw.got

    p = json.loads(out.read_text())
    p["params"].update({k: {"default": v} for k, v in {"samples": 1, "batch": 1, "steps": 1, "workers": 1, "prefetch": 1, "step_time": 0, "walk": False,
                                                       "sample_mean": size, "sample_sd": 0}.items()})
    out.write_text(json.dumps(p))
    d = subprocess.run([str(RUNNER_BIN), "dry-run", str(ast), "--params-file", str(out), "--replicas", "1", "--st-blksize", str(1 << 20), "--gpu", "0"], capture_output=True, text=True)
    assert d.returncode == 0, d.stderr
    planned = sum(int(n) for n in re.findall(r"\bread \S+\.npz .*-> (\d+)$", d.stdout, re.M))
    assert load("x", "mask", "spacing") == planned
    assert planned - 3_539_072 - 1000 <= load("x") < planned - (2 << 20)


def _one_line_failure(r, code=1):
    """A refusal in the suite's frame: the exit status, no traceback, the tool's name first."""
    assert r.returncode == code, (r.stdout, r.stderr)
    assert "Traceback" not in r.stderr, r.stderr
    assert r.stderr.startswith("aeiou-params "), r.stderr


@pytest.mark.parametrize("cmd", ["defaults", "check", "safetensors", "npz"])
@pytest.mark.parametrize("text", ["[]", "{}"])
def test_json_that_is_no_abstract_is_rejected_in_one_line(tmp_path, cmd, text):
    """JSON that is no abstract: `AST rejected`, exit 1, as aeiou-catalog describe and the runner
    say it, never a traceback from the first key the command reads (RC1 review)."""
    ast = tmp_path / "x.ast.json"
    ast.write_text(text)
    pset = tmp_path / "p.params.json"
    pset.write_text('{"params_version": 2, "abstract": "x", "params": {}}')
    args = {"defaults": [ast, "-o", tmp_path / "o.json"], "check": [ast, pset],
            "safetensors": [ast, pset, "-o", tmp_path / "o.json"], "npz": [ast, pset]}[cmd]
    r = _run([cmd, *args])
    _one_line_failure(r)
    assert "AST rejected" in r.stderr
    assert not (tmp_path / "o.json").exists()


def test_bad_inputs_and_options_are_one_line_errors(tmp_path):
    """Every input aeiou-params reads or writes fails in one line, and a bad option value is a
    usage error in the frame (exit 2), never a traceback (RC1 review)."""
    st, npz = ast_path("safetensors_load"), ast_path("npy_per_sample")
    out = tmp_path / "o.json"
    huge = tmp_path / "huge.safetensors"                     # a header longer than the file: no allocation
    huge.write_bytes((1 << 60).to_bytes(8, "little") + b"{}")
    flat = tmp_path / "flat.safetensors"                     # a header that is JSON but no tensor table
    head = b'{"a": 1}'
    flat.write_bytes(len(head).to_bytes(8, "little") + head)
    nojson = tmp_path / "nojson.safetensors"
    nojson.write_bytes((4).to_bytes(8, "little") + b"{{{{")
    for shard, words in [(huge, "not a safetensors file"), (flat, "not a safetensors file"),
                         (nojson, "not a safetensors file"), (tmp_path / "nope.safetensors", "No such file"),
                         (tmp_path, "Is a directory")]:
        r = _run(["safetensors", st, shard, "-o", out])
        _one_line_failure(r)
        assert words in r.stderr, r.stderr
    r = _run(["npz", npz, tmp_path / "nope.npz"])
    _one_line_failure(r)
    assert "No such file" in r.stderr
    r = _run(["defaults", npz, "-o", tmp_path / "no" / "dir.json"])
    _one_line_failure(r)
    assert "No such file" in r.stderr
    for opt in (["--tp", "0"], ["--tp", "-2"], ["--tp", "x"], ["--column", "("], ["--row", "[a"]):
        r = _run(["safetensors", st, huge, "-o", out, *opt])
        _one_line_failure(r, 2)
        assert f"argument {opt[0]}:" in r.stderr and "Usage: aeiou-params safetensors" in r.stderr, r.stderr
    assert not out.exists()


def _given_abstracts():
    """Two abstracts whose rules read a scalar parameter: a `normal` whose `max` is `hi`, drawn as
    the reuse distance of `x @ i - d` (V3 and min-above-max), and a dataset whose size is `sz` (V25)."""
    from aeiou import Workload, const, normal, when
    w = Workload("t")
    P = w.params(hi=10)
    ds = w.dataset("d", pattern="d/f{id:04}", layout="whole", access="indexed", count=4, size=const(4096), seed=1)
    with w.actor("gpu") as a:
        with a.loop("i", 4) as i:
            d = a.draw("d", normal(5, 1, min=1, max=P.hi))
            a.let("x", when(i > 0, a.ref("x").at(i - d), 0))
            a.stat(ds.file(a.ref("x")))
    v3 = w.build()
    w = Workload("t")
    P = w.params(sz=4096)
    ds = w.dataset("d", pattern="d/f{id:04}", layout="whole", access="indexed", count=4, size=P.sz, seed=1)
    with w.actor("gpu") as a:
        a.stat(ds.file(0))
    return v3, w.build()


@needs_runner
def test_text_given_for_a_number_names_the_parameter(tmp_path):
    """RC4 review: `--param batch=32K` was refused by the pointer of each place that reads it, never by `batch`; the runner and `check` say
    the same."""
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    ast, sha = _ast("file_per_sample")
    dast, _ = _ast("dcp_save")
    unit = " is not: give digits alone, with no unit or suffix"
    for name, abstract, value, want in [
            ("file_per_sample", ast, {"batch": "32K"}, 'batch: the kind is an integer, the value "32K"' + unit),
            ("file_per_sample", ast, {"files_per_directory": ""}, 'files_per_directory: the default is an integer, the value ""' + unit),
            ("file_per_sample", ast, {"batch": True}, "batch: the kind is an integer, the value true is not"),
            ("dcp_save", dast, {"item_bytes": [1, "2M"]}, 'item_bytes[1]: the kind is an integer, the value "2M"' + unit)]:
        assert params.check(abstract, {"params_version": 2, "abstract": name, "params": v2(value)}) == [f"params: {want}"]
        (k, v), = value.items()
        text = v if isinstance(v, str) else json.dumps(v)
        r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(ast_path(name)), "--param", f"{k}={text}"], capture_output=True, text=True, cwd=str(tmp_path))
        assert r.returncode == 1 and f"--param {want}" in r.stderr, r.stderr


GIVEN = [  # (abstract, given, the runner's `check_given` errors)
    ("v3", {"hi": 0}, ["t: actors/gpu/body/0/loop/body/0/let/value: normal: min 1 is above max 0",
                       "t: actors/gpu/body/0/loop/body/1/let/value/then: `x @` names a binding of this loop body, "
                       "so its index must be {sub: [{index: i}, e]} with e provably >= 1"]),
    ("v3", {"hi": 9}, []),
    ("v3", {"hi": 1}, []),
    ("v25", {"sz": -5}, ["t: datasets/d/size: a size below 0: it can be -5 (V25)"]),
    ("v25", {"sz": 8192}, []),
    ("v25", {"sz": 0}, []),
]


@needs_runner
@pytest.mark.parametrize("which,given,want", GIVEN, ids=[f"{w}-{g}" for w, g, _ in GIVEN])
def test_given_scalars_are_judged_by_every_rule_that_reads_them(tmp_path, which, given, want):
    """A given scalar is the value in effect for every rule the runner's `check_given` applies,
    not only V3's distribution minimums: a `max` below its `min` (and with it the V3 proof the
    `min` gave) and a dataset size below 0 (V25) were judged on the default, so `check` passed a
    file `run --params-file` refuses (RC1 review). Same verdict and words as the runner's."""
    v3, v25 = _given_abstracts()
    ast = {"v3": v3, "v25": v25}[which]
    pset = {"params_version": 2, "abstract": "t", "params": v2(given)}
    errs = params.check(ast, pset)
    assert sorted(errs) == sorted(f"params: invalid with the parameters given: {e}" for e in want), errs
    a, f = tmp_path / "t.ast.json", tmp_path / "t.params.json"
    a.write_text(json.dumps(ast))
    f.write_text(json.dumps(pset))
    r = _run(["check", a, f])
    assert r.returncode == (1 if want else 0), r.stdout + r.stderr
    # resolved here: CI gives a path relative to builder/, and the run below is in tmp_path
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(a), "--params-file", str(f)],
                       capture_output=True, text=True, cwd=str(tmp_path))
    if want:
        assert r.returncode == 1 and "invalid with the parameters given:" in r.stderr, r.stderr
        got = [ln.strip() for ln in r.stderr.split("invalid with the parameters given:", 1)[1].splitlines() if ln.strip()]
        assert sorted(got) == sorted(want), r.stderr
    else:
        assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("lit", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_non_json_numbers_in_a_parameter_file_are_refused(tmp_path, lit):
    """A parameter given as `Infinity` (or `NaN`, `-Infinity`, `1e400`), alone or nested, is not
    JSON to the runner's serde_json, which refuses the file; Python's `json` took it, so
    `aeiou-params check` judged a file `run --params-file` cannot read (RC1 review)."""
    ast = ast_path("file_per_sample")
    for i, value in enumerate([lit, f"[1, {lit}]", f'{{"x": {lit}}}']):
        f = tmp_path / f"t{i}.params.json"
        f.write_text(f'{{"params_version": 2, "abstract": "file_per_sample", "params": {{"step_time": {{"default": {value}}}}}}}\n')
        with pytest.raises(BuildError, match=f"{f.name}: .*(is not JSON|is out of range)"):
            params.load(f)
        r = _run(["check", ast, f])
        assert r.returncode == 1 and f"FAIL {f.name}" in r.stdout, r.stdout + r.stderr
        assert "is not JSON" in r.stdout or "is out of range" in r.stdout, r.stdout + r.stderr
        runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
        if runner.exists():
            r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(ast), "--params-file", str(f)],
                               capture_output=True, text=True, cwd=str(tmp_path))
            assert r.returncode == 1 and "not JSON" in r.stderr, r.stderr


@needs_runner
def test_a_file_pinned_to_the_builders_hash_is_taken_by_the_runner(tmp_path):
    """A float literal is read to the nearest f64 by both sides: the runner's serde_json read
    123456789.12345679 one ULP off, so a parameter file pinned to the hash `aeiou-params` computes
    passed `check` and was refused by `dry-run --params-file` as a file for another AST (RC1 review)."""
    a, f = tmp_path / "h.ast.json", tmp_path / "h.params.json"
    a.write_text('{"ast": "0.36", "name": "h", "params": {"sz": {"default": 123456789.12345679}}, '
                 '"datasets": {"d": {"layout": "whole", "access": "indexed", "pattern": "d/f{id:04}", "count": 4, "size": 4096, "seed": 1}}, '
                 '"actors": {"gpu": {"body": [{"compute": {"ns": {"param": "sz"}}}]}}}')
    f.write_text(json.dumps({"params_version": 2, "abstract": "h", "ast_sha256": emit.sha256(emit.load(a)), "params": v2({})}))
    r = _run(["check", a, f])
    assert r.returncode == 0, r.stdout + r.stderr
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(a), "--params-file", str(f)],
                       capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr


def test_duplicate_keys_and_lone_surrogates_in_a_parameter_file_are_refused(tmp_path):
    """A parameter file with a `\\u` escape of half a UTF-16 pair (`"doc": "a\\ud800"`) is not
    JSON to the runner's serde_json, which refuses it; Python's `json` took it, so
    `aeiou-params check` passed a file `run --params-file` cannot read (RC1 review, R21). A
    repeated key, which the runner reads as its last value, is refused too: no writer repeats
    one, and which of two values a file meant is not for a reader to guess."""
    import re
    ast = ast_path("file_per_sample")
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    for i, (body, said) in enumerate([
        ('"doc": "a\\ud800", "params": {}', "lone surrogate in hex escape (\\ud800)"),
        ('"params": {"step_time\\udfff": {"default": 1}}', "lone surrogate in hex escape (\\udfff)"),
        ('"params": {"step_time": {"default": 1}, "step_time": {"default": 2}}', "duplicate field `step_time`"),
        ('"params": {}, "params": {"step_time": {"default": 1}}', "duplicate field `params`"),
    ]):
        f = tmp_path / f"t{i}.params.json"
        f.write_text(f'{{"params_version": 2, "abstract": "file_per_sample", {body}}}\n')
        with pytest.raises(BuildError, match=re.escape(f"{f.name}: {said}")):
            params.load(f)
        r = _run(["check", ast, f])
        assert r.returncode == 1 and f"FAIL {f.name}" in r.stdout and said in r.stdout, r.stdout + r.stderr
        if runner.exists() and "surrogate" in said:
            r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(ast), "--params-file", str(f)],
                               capture_output=True, text=True, cwd=str(tmp_path))
            assert r.returncode == 1 and "not JSON" in r.stderr, r.stderr


def test_a_parameter_file_closing_a_cycle_is_refused_as_the_runner_refuses_it(tmp_path):
    """A value given to a parameter that names, through `param`s, the parameter itself (RC1
    review, R22): the runner's `check_given` and `aeiou-params check` refuse it with the cycle,
    rather than recursing without end in the rules that follow a `param` to its value."""
    a, f = tmp_path / "g.ast.json", tmp_path / "g.params.json"
    a.write_text(json.dumps({"ast": "0.36", "name": "g", "params": {"pa": {"default": {"mixture": [{"weight": 1, "dist": {"param": "pb"}}]}}, "pb": {"default": {"const": 3}}},
                             "actors": {"gpu": {"body": [{"compute": {"ns": {"draw": {"param": "pa"}}}}]}}}))
    f.write_text(json.dumps({"params_version": 2, "abstract": "g", "params": v2({"pb": {"const": {"param": "pa"}}})}))
    want = ["g: params/pa: parameter `pa` is defined through itself (pa -> pb -> pa) (V1)",
            "g: params/pb: parameter `pb` is defined through itself (pb -> pa -> pb) (V1)"]
    r = _run(["check", a, f])
    assert r.returncode == 1 and "Traceback" not in r.stderr, r.stdout + r.stderr
    assert [ln.split("invalid with the parameters given: ", 1)[1] for ln in r.stdout.splitlines() if "(V1)" in ln] == want, r.stdout
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    if runner.exists():
        r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(a), "--params-file", str(f)], capture_output=True, text=True, cwd=str(tmp_path))
        assert r.returncode == 1 and [ln.strip() for ln in r.stderr.splitlines() if "(V1)" in ln] == want, r.stderr


def test_no_output_replaces_a_file_the_command_reads(tmp_path):
    """RC5: `-o` naming the shard, the archive, the abstract, or a case's own files wrote over it and
    exited 0; a link of either kind is the file it leads to."""
    import numpy as np
    from test_lock import _tree
    header = json.dumps({"lm_head.weight": {"dtype": "F32", "shape": [8, 8], "data_offsets": [0, 256]}}).encode()
    shard, archive, ast = tmp_path / "m.safetensors", tmp_path / "a.npz", tmp_path / "x.ast.json"
    shard.write_bytes(len(header).to_bytes(8, "little") + header + bytes(256))
    np.savez(archive, x=np.zeros((4, 4)))
    ast.write_bytes(ast_path("file_per_sample").read_bytes())
    soft, hard = tmp_path / "soft", tmp_path / "hard"
    soft.symlink_to(shard)
    os.link(shard, hard)
    case = _tree(tmp_path, {"job.params.json": {"params": v2({"batch": 4, "step_time": 5})}})
    rules = tmp_path / "rules.json"
    rules.write_text('{"rules_version": 1}')
    tensors, npy = ["safetensors", ast_path("safetensors_load"), shard], ["npz", ast_path("npy_per_sample"), archive]
    for args, out, kept, what in [(tensors, shard, shard, "the shard"), (tensors, soft, shard, "the shard"), (tensors, hard, shard, "the shard"),
                                  (npy, archive, archive, "the archive"), (["defaults", ast], ast, ast, "the abstract"),
                                  (["lock", case], case / "case.toml", case / "case.toml", "the case's"),
                                  (["lock", case], case / "job.params.json", case / "job.params.json", "the case's"),
                                  (["lock", case], case.parents[1] / "toy.ast.json", case.parents[1] / "toy.ast.json", "the case's"),
                                  (["lock", case, "--rules", rules], rules, rules, "--rules")]:
        before = kept.read_bytes()
        r = _run([*args, "-o", out])
        assert kept.read_bytes() == before, args
        assert r.returncode == 2 and f"-o {out}: the same file as {what} " in r.stderr, r.stderr
    assert _run(["defaults", ast, "-o", "/dev/null"]).returncode == 0          # a device is replaced by nothing
    out = tmp_path / "o.json"
    assert _run([*tensors, "--tp", "8", "-o", out]).returncode == 0 == _run([*tensors, "-o", out]).returncode   # its own output, again

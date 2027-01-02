"""Use cases, benchmark rules, and the lock (contract 0.11, DESIGN_REVIEW.md §3.78): the
constraint parser, a use case's fragments combined by agreement, the rules' freeze by state,
`aeiou-params lock`, a stale or missing lock, `aeiou-build` re-locking the cases of what it
rebuilt, and every committed case's lock current."""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
BUILDER = HERE.parent
ROOT = BUILDER.parent
WORKLOADS = ROOT / "workloads"
sys.path.insert(0, str(BUILDER))

from aeiou import cli, lock  # noqa: E402
from aeiou.nodes import BuildError  # noqa: E402

SCRIPT = '''from aeiou import MiB, Workload, const, st_blksize
w = Workload("toy")
w.param("batch", kind=int, unit="count")
w.param("step_time", kind=int, unit="ns")
w.param("workers", 2, unit="count")
w.param("samples", 64, unit="count", scale=True)
w.param("hdr_read", st_blksize(of="train", fallback=1 * MiB), unit="bytes")
train = w.dataset("train", pattern="train/{id:05}", layout="whole", access="map", count=w.P.samples, size=const(4096), seed=1)
with w.actor("gpu") as g:
    with g.loop("s", 2):
        with g.loop("j", w.P.batch):
            f = g.let("f", train.consume())
            g.open(f, "RDONLY"); g.read(f, w.P.hdr_read, repeat="until_eof"); g.close(f)
        g.compute(w.P.step_time)
if __name__ == "__main__":
    w.write()
'''


def _tree(tmp_path, fragments: dict, runs=None) -> pathlib.Path:
    """A workloads/ tree with the toy mechanism built and a case `job-h100` of `fragments`."""
    mech = tmp_path / "workloads" / "input-pipeline" / "toy"
    case = mech / "cases" / "job-h100"
    case.mkdir(parents=True)
    (mech / "toy.py").write_text(SCRIPT, encoding="utf-8")
    assert cli.main([str(mech / "toy.py")]) == 0
    for name, body in fragments.items():
        (case / name).write_text(json.dumps({"params_version": 2, "abstract": "toy", **body}), encoding="utf-8")
    runs = runs or [("toy", list(fragments))]
    (case / "case.toml").write_text("kind = \"use-case\"\n" + "".join(
        f"\n[[run]]\nast = \"{a}\"\nparams = {json.dumps(fs)}\n" for a, fs in runs), encoding="utf-8")
    return case


def _lock(case, **kw):
    return lock.make_lock(case, workloads=case.parents[3], **kw)


def test_a_constraint_is_parsed_into_the_ast_expression_form():
    expr, names = lock.parse_constraint("fact.dataset_bytes >= 5 * fact.sum_host_mem")
    assert expr == {"ge": [{"fact": "dataset_bytes"}, {"mul": [5, {"fact": "sum_host_mem"}]}]}
    assert names == ["fact.dataset_bytes", "fact.sum_host_mem"]
    expr, names = lock.parse_constraint("not (result.min_gpu_busy_fraction < 0.9) and fact.min_samples_per_gpu >= 2_000 or -1 == min(fact.a div 2, fact.b mod 3) - 4")
    assert expr == {"or": [{"and": [{"not": {"lt": [{"result": "min_gpu_busy_fraction"}, 0.9]}}, {"ge": [{"fact": "min_samples_per_gpu"}, 2000]}]},
                           {"eq": [{"neg": 1}, {"sub": [{"min": [{"div": [{"fact": "a"}, 2]}, {"mod": [{"fact": "b"}, 3]}]}, 4]}]}]}
    assert names == ["fact.a", "fact.b", "fact.min_samples_per_gpu", "result.min_gpu_busy_fraction"]
    # a timeline span's results name the span (brief item 72 (7) step 5)
    expr, names = lock.parse_constraint("result.span.load.p99_s <= 2 and result.lag.max_s < 30")
    assert expr == {"and": [{"le": [{"result": "span.load.p99_s"}, 2]}, {"lt": [{"result": "lag.max_s"}, 30]}]}
    assert names == ["result.lag.max_s", "result.span.load.p99_s"]
    for bad, needle in [("samples >= 4", "`samples` is not a number, a `fact.` or `result.` name"),
                        ("params.batch >= 4", "`params.batch` is not"),
                        ("fact.a <= fact.b <= fact.c", "one comparison at a time"),
                        ("fact.a >= ", "expected more, got the end"),
                        ("fact.a >= 1 )", "unexpected `)`"),
                        ("fact.a ^ 2", "cannot read `^ 2`")]:
        with pytest.raises(BuildError, match=re.escape(needle)):
            lock.parse_constraint(bad)


def test_a_constraint_names_what_the_runner_and_the_abstract_have(tmp_path):
    """`schema/constraint-names.json`, which the runner's `case.rs` is held to as well (RC3
    review): the names both define, each text's names, a phase's with the hyphens IO500's have
    among them, and each name refused with its reason, when a case is locked and not after its
    run."""
    doc = json.loads((ROOT / "schema" / "constraint-names.json").read_text(encoding="utf-8"))
    assert (list(lock._NAMES), list(lock._GROUP_STATS), list(lock._LAG_STATS), list(lock._EMIT_STATS), list(lock._PHASE_MARKS)) == \
        (doc["fixed"], doc["group"], doc["lag"], doc["emit"], doc["phase"])
    for d in (doc, *doc["others"]):
        phases, computed = lock._phase_labels(d["abstract"])
        assert not computed
        for text, names in d["taken"]:
            assert lock.parse_constraint(text, phases=phases)[1] == names, text
            lock.check_names(text, names, d["abstract"])
        for name, why in d["refused"]:
            text = f"{name} <= 1"
            assert lock.parse_constraint(text, phases=phases)[1] == [name], text
            with pytest.raises(BuildError, match=re.escape(why)):
                lock.check_names(text, [name], d["abstract"])
    # a phase whose name is computed may be called anything: the name ends at its first mark
    text = "result.phase.shard-7.wall_s-result.phase.b.wall_s <= 1"
    names = lock.parse_constraint(text)[1]
    assert names == ["result.phase.b.wall_s", "result.phase.shard-7.wall_s"]
    lock.check_names(text, names, {"actors": {"g": {"body": [{"phase": {"name": {"param": "p"}, "body": []}}]}}})
    # one a `table` names has the names of its values, no others
    table = {"table": {"at": {"actor": "id"}, "values": ["x", "y"], "else": "z"}}
    named = {"actors": {"g": {"body": [{"phase": {"name": table, "body": []}}]}}}
    for p in "xyz":
        lock.check_names(text, [f"result.phase.{p}.wall_s"], named)
    with pytest.raises(BuildError, match="the abstract has no phase `b`"):
        lock.check_names(text, ["result.phase.b.wall_s"], named)
    # `aeiou-params lock` asks, of the case's constraints and of a rules file's
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}}}})
    toml = (case / "case.toml").read_text()
    (case / "case.toml").write_text(toml + '\n[[constraint]]\nexpr = "result.emit.nosuch <= 100"\n')
    with pytest.raises(BuildError, match="the abstract emits no `nosuch`"):
        _lock(case)
    (case / "case.toml").write_text(toml)
    rules = tmp_path / "bench.rules.json"
    rules.write_text(json.dumps({"rules_version": 1, "constraints": [{"expr": "result.phase.a-b.wall_s <= 100"}]}))
    with pytest.raises(BuildError, match="the abstract has no phase `a-b`"):
        _lock(case, rules=rules)


def test_a_use_case_resolves_by_agreement_into_a_lock(tmp_path):
    case = _tree(tmp_path, {"job.params.json": {"params": {"workers": {"locked": 4}, "batch": {"default": 7}}},
                            "h100.params.json": {"params": {"batch": {"default": 7}, "step_time": {"locked": 323000000}},
                                                 "run": {"posix": {"default": "sync"}}}})
    doc = _lock(case)
    assert doc["name"] == "toy/job-h100"
    run, = doc["runs"]
    assert (run["name"], run["abstract"]) == ("toy", "input-pipeline/toy/toy.ast.json")
    assert run["params"] == {"batch": {"default": 7}, "hdr_read": {"default": {"from": "st_blksize", "of": "train", "fallback": 1048576}},
                             "pp": {"default": 1}, "samples": {"default": 64}, "step_time": {"locked": 323000000}, "tp": {"default": 1},
                             "workers": {"locked": 4}}      # tp and pp the builder declares (contract 0.32)
    assert run["sources"]["batch"] in ("input-pipeline/toy/cases/job-h100/job.params.json", "input-pipeline/toy/cases/job-h100/h100.params.json")
    assert run["sources"]["hdr_read"] == "abstract" and run["sources"]["step_time"].endswith("h100.params.json")
    assert (run["run"], run["run_sources"]) == ({"posix": {"default": "sync"}}, {"posix": "input-pipeline/toy/cases/job-h100/h100.params.json"})
    assert doc["provenance"]["case"] == "input-pipeline/toy/cases/job-h100/case.toml"
    assert [f["path"] for f in doc["provenance"]["fragments"]] == ["input-pipeline/toy/cases/job-h100/h100.params.json", "input-pipeline/toy/cases/job-h100/job.params.json"]
    text = lock.render(doc)
    assert json.loads(text) == doc and '        "batch": {"default": 7},\n' in text, "one value to a line"
    # a parameter the use case leaves required stays required
    case2 = _tree(tmp_path / "b", {"job.params.json": {"params": {"batch": {"default": 7}}}})
    assert _lock(case2)["runs"][0]["params"]["step_time"] == {"required": True}


def test_fragments_that_disagree_are_refused_naming_both(tmp_path):
    case = _tree(tmp_path, {"a.params.json": {"params": {"batch": {"default": 7}}}, "b.params.json": {"params": {"batch": {"default": 8}}}})
    with pytest.raises(BuildError, match=r"params `batch`: input-pipeline/toy/cases/job-h100/a.params.json sets \{\"default\": 7\}, "
                                         r"input-pipeline/toy/cases/job-h100/b.params.json sets \{\"default\": 8\}; fragments of one use case agree"):
        _lock(case)
    case = _tree(tmp_path / "s", {"a.params.json": {"params": {"batch": {"default": 7}}}, "b.params.json": {"params": {"batch": {"locked": 7}}}})
    with pytest.raises(BuildError, match="sets \\{\"default\": 7\\}.*sets \\{\"locked\": 7\\}"):
        _lock(case)
    # a fragment's value is held to the abstract's kind, as `aeiou-params check` holds it
    case = _tree(tmp_path / "k", {"a.params.json": {"params": {"batch": {"default": 2.5}}}})
    with pytest.raises(BuildError, match="batch: the kind is an integer, the value 2.5 is not"):
        _lock(case)


def test_a_rule_over_several_values_is_judged_of_the_case_not_of_a_fragment(tmp_path):
    """RC4: each fragment was judged with the abstract's defaults for what the others give, so two
    that fit together were refused, and two that do not made a lock the runner refused."""
    ast = {"ast": "0.36", "name": "t", "params": {"lo": {"default": 1}, "hi": {"default": 10}}, "actors": {"gpu": {"count": 1, "body": [
        {"compute": {"ns": {"draw": {"normal": {"mean": 25, "sd": 1, "min": {"param": "lo"}, "max": {"param": "hi"}}}}}}]}}}
    a, b = tmp_path / "a.params.json", tmp_path / "b.params.json"

    def resolve(lo, hi, files):
        for f, k, v in ((a, "lo", lo), (b, "hi", hi)):
            f.write_text(json.dumps({"params_version": 2, "abstract": "t", "params": {k: {"locked": v}}}))
        return lock.resolve_run(ast, "t.ast.json", "0" * 64, files, tmp_path, {})["params"]

    for files in ([a, b], [b, a]):
        assert resolve(20, 30, files) == {"lo": {"locked": 20}, "hi": {"locked": 30}}
        with pytest.raises(BuildError, match=r"a.params.json \+ b.params.json: invalid with the parameters given.*min 8 is above max 3"):
            resolve(8, 3, files)


def test_a_case_names_an_abstract_once(tmp_path):
    """RC4: `--case-run` names a run by its abstract, so a second run of one was reached by none."""
    case = _tree(tmp_path, {"job.params.json": {"params": {"batch": {"default": 7}}}})
    toml = (case / "case.toml").read_text()
    (case / "case.toml").write_text(toml + '\n[[run]]\nast = "toy"\n')
    with pytest.raises(BuildError, match=r"a second \[\[run\]\] of `toy`"):
        _lock(case)


def test_the_rules_freeze_by_state_and_copy_their_constraints_in(tmp_path):
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}, "step_time": {"default": 323000000}},
                                                 "run": {"posix": {"default": "sync"}}}})
    rules = tmp_path / "bench.rules.json"
    rules.write_text(json.dumps({"rules_version": 1, "name": "bench-2026", "doc": "a benchmark",
                                 "freeze": {"defaults": "locked", "scale": "required", "identity_options": "locked"},
                                 "constraints": [{"expr": "fact.dataset_bytes >= 5 * fact.sum_host_mem", "doc": "5x DRAM"}]}))
    doc = _lock(case, rules=rules)
    run, = doc["runs"]
    assert run["params"]["batch"] == {"locked": 7} and run["params"]["workers"] == {"locked": 2}
    assert run["params"]["hdr_read"] == {"locked": {"from": "st_blksize", "of": "train", "fallback": 1048576}}, "the rule is locked, not a number"
    assert run["params"]["samples"] == {"required": True} and run["sources"]["samples"] == "rules"
    assert run["run"] == {"posix": {"locked": "sync"}}
    assert doc["freeze"] == {"defaults": "locked", "scale": "required", "identity_options": "locked"} and doc["doc"] == "a benchmark"
    assert doc["constraints"] == [{"text": "fact.dataset_bytes >= 5 * fact.sum_host_mem", "names": ["fact.dataset_bytes", "fact.sum_host_mem"], "doc": "5x DRAM",
                                   "expr": {"ge": [{"fact": "dataset_bytes"}, {"mul": [5, {"fact": "sum_host_mem"}]}]}}]
    assert doc["provenance"]["rules"]["path"] == "bench.rules.json", "a file outside workloads/ by its name, so the lock is the same on every site"
    # a scale parameter the use case locked cannot be made required
    case = _tree(tmp_path / "s", {"h.params.json": {"params": {"samples": {"locked": 64}}}})
    with pytest.raises(BuildError, match="a `scale` parameter, which the rules make required, is locked by"):
        _lock(case, rules=rules)
    for body, needle in [({"rules_version": 1, "params": {}}, "unknown key `params`"),
                         ({"rules_version": 1, "freeze": {"defaults": "required"}}, 'freeze: `defaults: "required"` is not one of'),
                         ({"rules_version": 1, "constraints": [{"expr": "batch > 1"}]}, "`batch` is not a number"),
                         ({"rules_version": 2}, "not a rules file"),
                         # (RC4) of another shape: a traceback, or taken
                         ({"rules_version": True}, "not a rules file"),
                         ({"rules_version": 1, "freeze": "x"}, "`freeze` is not a table"),
                         ({"rules_version": 1, "freeze": None}, "`freeze` is not a table"),
                         ({"rules_version": 1, "constraints": None}, "`constraints` is not a list"),
                         ({"rules_version": 1, "constraints": "ab"}, "`constraints` is not a list"),
                         ({"rules_version": 1, "constraints": [{"expr": "fact.replicas >= 1", "doc": 5}]}, "a constraint is "),
                         ({"rules_version": 1, "name": 5}, "`name` is not a text"),
                         ({"rules_version": 1, "doc": ["x"]}, "`doc` is not a text")]:
        rules.write_text(json.dumps(body))
        with pytest.raises(BuildError, match=needle):
            lock.load_rules(rules)


def test_a_cases_own_constraints_read_its_parameters(tmp_path):
    """Brief item 85, E6 (2026-12-01): vLLM's startup check is a case constraint judged at
    resolve, so a case may state constraints of its own in `case.toml` (`[[constraint]]`, `expr`
    and `doc`), over the runner's names and its parameters, `param.NAME`, a number every run's
    abstract declares, never the run's scale or one the storage reports. A rules file still names
    no parameter, and the lock holds the rules' constraints, then the case's."""
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}}}})
    toml = (case / "case.toml").read_text()
    (case / "case.toml").write_text(toml + '\n[[constraint]]\nexpr = "param.batch * param.workers <= param.samples"\ndoc = "a startup check"\n')
    rules = tmp_path / "bench.rules.json"
    rules.write_text(json.dumps({"rules_version": 1, "constraints": [{"expr": "fact.replicas >= 1"}]}))
    doc = _lock(case, rules=rules)
    assert doc["constraints"] == [
        {"text": "fact.replicas >= 1", "names": ["fact.replicas"], "expr": {"ge": [{"fact": "replicas"}, 1]}},
        {"text": "param.batch * param.workers <= param.samples", "names": ["param.batch", "param.samples", "param.workers"],
         "doc": "a startup check", "expr": {"le": [{"mul": [{"param": "batch"}, {"param": "workers"}]}, {"param": "samples"}]}}]
    # the scale's tp and pp are 1 where the abstract declares none, as the runner has them (RC4)
    lock.check_param_names("param.tp * param.pp == 1", ["param.pp", "param.tp"], [{"name": "bare", "params": {}}])
    for expr, needle in [("param.nope >= 1", "the abstract `toy` declares no parameter `nope`"),
                         ("param.replicas >= 1", "`param.replicas` is the run's scale, read as fact.replicas"),
                         ("param.hdr_read >= 1", "parameter `hdr_read` is the storage's, known only at the gate"),
                         ("param.batch.x >= 1", "`param.batch.x` is not a number, a `fact.`, `result.`, or `param.` name")]:
        (case / "case.toml").write_text(toml + f'\n[[constraint]]\nexpr = "{expr}"\n')
        with pytest.raises(BuildError, match=re.escape(needle)):
            _lock(case)
    (case / "case.toml").write_text(toml + '\n[[constraint]]\nexpr = "param.batch >= 1"\nwhy = "x"\n')
    with pytest.raises(BuildError, match=re.escape("a constraint is `expr`, `doc`, and `invalid`")):
        _lock(case)
    rules.write_text(json.dumps({"rules_version": 1, "constraints": [{"expr": "param.batch >= 1"}]}))
    with pytest.raises(BuildError, match="a rules file names no parameter"):
        lock.load_rules(rules)


def test_aeiou_params_lock_writes_beside_the_case_and_a_stale_lock_is_found(tmp_path):
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}}}})
    wl = case.parents[3]
    assert lock.stale(case, workloads=wl).startswith("no case.lock.json: make it with `aeiou-params lock")
    env = {**os.environ, "PYTHONPATH": str(BUILDER)}
    r = subprocess.run([sys.executable, "-m", "aeiou.params", "lock", str(case)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "toy/job-h100  1 run(s)" in r.stdout and "required: step_time" in r.stdout
    assert lock.stale(case, workloads=wl) is None
    (case / "h100.params.json").write_text(json.dumps({"params_version": 2, "abstract": "toy", "params": {"batch": {"default": 8}}}))
    assert "case.lock.json is stale" in lock.stale(case, workloads=wl)
    r = subprocess.run([sys.executable, "-m", "aeiou.params", "lock"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "<CASE>" in r.stderr


def test_a_lock_is_the_same_whatever_directory_its_case_is_named_from(tmp_path, monkeypatch, capsys):
    """The lock's name is its mechanism's and its case's directories, which a relative path need not spell:
    `lock cases/x` wrote the name `/x`, and `lock .` looked for the abstract in the wrong directory."""
    from aeiou import params
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}}}})
    want = lock.render(_lock(case))
    assert json.loads(want)["name"] == "toy/job-h100"
    f = case / lock.LOCK_FILE
    for cwd, arg in ((case, "."), (case.parent, "job-h100"), (case.parents[1], "cases/job-h100"), (case.parents[1], "cases/job-h100/")):
        monkeypatch.chdir(cwd)
        assert params.main(["lock", arg]) == 0, (arg, capsys.readouterr().err)
        assert f.read_text(encoding="utf-8") == want, arg
        assert lock.stale(arg, workloads=case.parents[3]) is None, arg
        f.unlink()
    # and as `aeiou-build` re-locks it, given its script from the mechanism's directory
    monkeypatch.chdir(case.parents[1])
    f.write_text("{}", encoding="utf-8")
    assert cli.main(["toy.py"]) == 0
    assert f.read_text(encoding="utf-8") == want


def test_aeiou_build_relocks_the_cases_of_what_it_rebuilt(tmp_path, capsys):
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}}}})
    wl = case.parents[3]
    (case / lock.LOCK_FILE).write_text(lock.render(_lock(case)))
    before = json.loads((case / lock.LOCK_FILE).read_text())["runs"][0]["ast_sha256"]
    script = case.parents[1] / "toy.py"
    script.write_text(SCRIPT.replace('w.param("workers", 2,', 'w.param("workers", 3,'))
    capsys.readouterr()
    assert cli.main([str(script)]) == 0
    assert f"relocked {case / lock.LOCK_FILE}" in capsys.readouterr().out
    after = json.loads((case / lock.LOCK_FILE).read_text())["runs"][0]
    assert after["ast_sha256"] != before and after["params"]["workers"] == {"default": 3}
    assert lock.stale(case, workloads=wl) is None
    # a case with no lock is its author's to lock: the build leaves it alone
    (case / lock.LOCK_FILE).unlink()
    assert cli.main([str(script)]) == 0 and not (case / lock.LOCK_FILE).exists()


def test_aeiou_build_leaves_a_lock_made_with_rules_alone(tmp_path, capsys):
    """RC6: made again without them, it lost its freeze and constraints: a run that did not pass then did."""
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}}}})
    f = case / lock.LOCK_FILE
    held = json.loads(lock.render(_lock(case)))
    held["provenance"]["rules"] = {"path": "wg/rules.json", "sha256": "0" * 64, "name": "wg"}
    f.write_text(lock.render(held))
    before = f.read_bytes()
    script = case.parents[1] / "toy.py"
    capsys.readouterr()
    assert cli.main([str(script)]) == 0 and f.read_bytes() == before and not capsys.readouterr().err  # its abstract as it was
    script.write_text(SCRIPT.replace('w.param("workers", 2,', 'w.param("workers", 3,'))
    capsys.readouterr()
    assert cli.main([str(script)]) == 1 and f.read_bytes() == before
    out = capsys.readouterr()
    assert "relocked" not in out.out and "wg/rules.json" in out.err and "aeiou-params lock" in out.err


def test_every_committed_case_has_a_current_lock():
    cases = sorted(p.parent for p in WORKLOADS.rglob("case.toml"))
    assert len(cases) >= 16
    problems = [f"{c.relative_to(WORKLOADS)}: {why}" for c in cases if (why := lock.stale(c, workloads=WORKLOADS))]
    assert not problems, "\n".join(problems)


def test_a_lock_carries_the_attributes_every_result_prints(tmp_path):
    """Brief item 85, E3 (2026-12-01): every result prints the accelerator and the model's
    architecture beside the GPU shape, and the lock is the one file a run reads (`--case-file`),
    so it carries them from `case.toml`, the ones the case states and no other; a lock of a case
    that states neither has no `attributes`. They are not parameters: the workload id is unmoved."""
    case = _tree(tmp_path, {"h100.params.json": {"params": {"batch": {"default": 7}}}})
    assert "attributes" not in _lock(case)
    toml = (case / "case.toml").read_text()
    (case / "case.toml").write_text('accelerator = "h100"\nmodel-architecture = "moe"\nmodality = "agentic"\n' + toml)
    doc = _lock(case)
    assert doc["attributes"] == {"accelerator": "h100", "model-architecture": "moe"}
    assert list(doc)[:3] == ["lock_version", "name", "attributes"]
    assert json.loads(lock.render(doc)) == doc
    (case / "case.toml").write_text('model-architecture = "dense"\n' + toml)
    assert _lock(case)["attributes"] == {"model-architecture": "dense"}


def test_every_lock_fits_its_schema():
    import jsonschema
    from referencing import Registry, Resource
    reg = Registry()
    for n in ("abstract-ast", "rules"):
        reg = reg.with_resource(f"{n}.schema.json", Resource.from_contents(json.loads((ROOT / "schema" / f"{n}.schema.json").read_text())))
    v = jsonschema.Draft202012Validator(json.loads((ROOT / "schema" / "lock.schema.json").read_text()), registry=reg)
    for f in sorted(WORKLOADS.rglob(lock.LOCK_FILE)):
        assert not list(v.iter_errors(json.loads(f.read_text()))), f


# ---------------------------------------------------------------- npy_per_sample and its use case

NPY = WORKLOADS / "input-pipeline/map/npy-per-sample"
# the Unet3D job: the WG's reference workload (its DLIO configs unet3d_{a100,h100,b200}.yaml, sizes
# provisional, 2026-10-23), the job values shared and one fragment per accelerator (item 39)
UNET3D_JOB = {"workers": 4, "prefetch": 2, "steps": 500, "samples": 50_000,
              "sample_mean": 146_600_628, "sample_sd": 68_341_808}
UNET3D_GPU = {"a100": {"batch": 7, "step_time": 636_000_000}, "h100": {"batch": 7, "step_time": 323_000_000},
              "b200": {"batch": 7, "step_time": 162_000_000}}
UNET3D_H100 = UNET3D_JOB | UNET3D_GPU["h100"]


def test_npy_per_sample_leaves_the_job_and_the_gpu_to_its_use_case():
    """DESIGN_REVIEW.md §3.78 points 1, 4, and 11: what the job and the model on a GPU set has no
    default (a use case gives it), `samples` is the submission's scale, and the reads Python's
    BufferedReader sizes are st_blksize, which the storage reports."""
    p = json.loads((NPY / "npy_per_sample.ast.json").read_text())["params"]
    for k in UNET3D_H100:
        assert "default" not in p[k] and p[k]["kind"] == "int", k
    assert p["samples"].get("scale") is True
    for k in ("hdr_read", "xfer", "inv_read"):
        assert p[k]["default"] == {"from": "st_blksize", "of": "train", "fallback": 1 << 20}, k


def test_unet3d_is_a_use_case_per_accelerator_sharing_one_job_fragment():
    """Item 39 (DESIGN_REVIEW.md §3.81): the Unet3D job is one use case per accelerator, each the
    mechanism's job fragment and its accelerator's (batch, step_time), the WG's reference values;
    B200's step time is the WG's H100 halved, not a measurement, and says so."""
    import tomllib
    job = json.loads((NPY / "jobs/unet3d.params.json").read_text())
    assert job["params"] == {k: {"default": v} for k, v in UNET3D_JOB.items()}
    assert "provisional" in job["doc"]
    vocabulary = tomllib.loads((WORKLOADS / "attributes.toml").read_text())["attribute"]["accelerator"]["values"]
    for acc, values in UNET3D_GPU.items():
        case = NPY / f"cases/unet3d-{acc}"
        rec = tomllib.loads((case / "case.toml").read_text())
        assert (rec["kind"], rec["accelerator"]) == ("use", acc) and acc in vocabulary
        assert rec["run"] == [{"ast": "npy_per_sample", "params": ["../../jobs/unet3d.params.json", f"{acc}.params.json"]}]
        gpu = json.loads((case / f"{acc}.params.json").read_text())
        assert gpu["params"] == {k: {"default": v} for k, v in values.items()}, "the model on a GPU (§3.78 point 1)"
        assert f"unet3d_{acc}.yaml" in gpu["doc"], acc
        (run,) = json.loads((case / lock.LOCK_FILE).read_text())["runs"]
        assert {k: run["params"][k] for k in UNET3D_JOB | values} == {k: {"default": v} for k, v in (UNET3D_JOB | values).items()}
        assert run["sources"]["sample_sd"] == "input-pipeline/map/npy-per-sample/jobs/unet3d.params.json"
        assert lock.stale(case, workloads=WORKLOADS) is None
    assert "not measured" in json.loads((NPY / "cases/unet3d-b200/b200.params.json").read_text())["doc"]


def test_the_example_cases_of_npy_per_sample_give_every_required_value():
    """The traced examples give every value the abstract requires, `step_time` the old default
    and said so (never fitted: the trace's compute is the stand-in's)."""
    required = {k for k, p in json.loads((NPY / "npy_per_sample.ast.json").read_text())["params"].items() if "default" not in p}
    for case in ("npy-8mib", "npy-140mib"):
        doc = json.loads((NPY / "cases" / case / "params.json").read_text())
        assert required <= set(doc["params"]), case
        assert doc["params"]["step_time"] == {"default": 323_000_000} and "not fitted" in doc["doc"], case


# ---------------------------------------------------------------- the untraced containers and their cases

# what each abstract's defaults held until 2026-10-22, placeholders never measured: a case of kind
# `unsettled` holds them, untraced (item 33, part 5b; DESIGN_REVIEW.md §3.78 points 1 and 4)
STREAM_DEFAULTS = {"batch": 256, "samples_per_file": 1024, "cycle": 4, "prefetch": 1, "steps": 500,
                   "step_time": 105_000_000, "decode": 0, "samples": 1_281_167, "sample_median": 110 << 10}
UNTRACED = {
    "hdf5_map": (WORKLOADS / "input-pipeline/map/hdf5", "rgb256-rows",
                 {"batch": 32, "workers": 8, "prefetch": 2, "steps": 500, "step_time": 105_000_000,
                  "samples_per_file": 512, "samples": 1_000_000}),
    "parquet_stream": (WORKLOADS / "input-pipeline/stream/parquet", "imagenet-rows",
                       # but its samples, whole shards since 2026-12-29: the old count's short last one is refused (brief item 31)
                       {**STREAM_DEFAULTS, "samples": 1_281_024}),
    "tfrecord_stream": (WORKLOADS / "input-pipeline/stream/tfrecord", "imagenet-records", STREAM_DEFAULTS),
}


@pytest.mark.parametrize("ast", sorted(UNTRACED))
def test_the_untraced_containers_leave_the_job_and_the_gpu_to_a_case(ast):
    """DESIGN_REVIEW.md §3.78 points 1 and 4: the job's values and the model's on a GPU have no
    default, and `samples` is the submission's scale; the library's values keep theirs."""
    mech, _, old = UNTRACED[ast]
    p = json.loads((mech / f"{ast}.ast.json").read_text())["params"]
    for k in old:
        assert "default" not in p[k] and p[k]["kind"] == "int", k
    assert p["samples"].get("scale") is True
    assert {k for k, v in p.items() if "default" not in v} == set(old)


@pytest.mark.parametrize("ast", sorted(UNTRACED))
def test_an_untraced_container_has_an_unsettled_case_of_its_old_defaults(ast):
    """Each mechanism's one case holds the values its defaults held, each a default, said to be
    untraced: kind `unsettled`, no capture, a lock that is current, and no `[defaults]` row left."""
    import tomllib
    mech, name, old = UNTRACED[ast]
    case = mech / "cases" / name
    rec = tomllib.loads((case / "case.toml").read_text())
    assert rec["kind"] == "unsettled" and "accelerator" not in rec
    assert rec["run"] == [{"ast": ast, "params": "params.json"}]
    assert not (case / "captures").exists()
    doc = json.loads((case / "params.json").read_text())
    assert "untraced" in doc["doc"] and "not measured" in doc["doc"]
    assert doc["params"] == {k: {"default": v} for k, v in old.items()}
    (run,) = json.loads((case / lock.LOCK_FILE).read_text())["runs"]
    assert {k: run["params"][k] for k in old} == {k: {"default": v} for k, v in old.items()}
    assert lock.stale(case, workloads=WORKLOADS) is None
    assert "untraced" in (case / "README.md").read_text()
    assert "defaults" not in tomllib.loads((mech / "mechanism.toml").read_text())
    assert not (mech / "shape.defaults.json").exists() and not (mech / "DESCRIPTION.defaults.md").exists()


def test_the_release_tarball_carries_every_lock_and_what_it_pins():
    """The release workflow's file filter (`.github/workflows/release.yml`) keeps every case's
    lock and the abstract each lock pins, so `aeiou run --case` works in the unpacked tarball."""
    m = re.search(r"git ls-files workloads \| grep -E '([^']+)'", (ROOT / ".github/workflows/release.yml").read_text())
    keep = re.compile(m.group(1))
    files = subprocess.run(["git", "ls-files", "workloads"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    shipped = {f for f in files if keep.search(f)}
    locks = sorted(f for f in files if f.endswith("/" + lock.LOCK_FILE))
    assert locks and set(locks) <= shipped, sorted(set(locks) - shipped)
    for f in locks:
        for run in json.loads((ROOT / f).read_text())["runs"]:
            assert "workloads/" + run["abstract"] in shipped, (f, run["abstract"])


# ---------------------------------------------------------------- file_per_sample and its case

FPS = WORKLOADS / "input-pipeline/map/file-per-sample"
# what file_per_sample's defaults held until 2026-10-22, placeholders never measured as a job: a
# case of kind `unsettled` holds them (item 33, part 5c; DESIGN_REVIEW.md §3.78 points 1 and 4)
FPS_DEFAULTS = {"batch": 32, "workers": 8, "prefetch": 2, "steps": 500, "step_time": 105_000_000,
                "samples": 50_000_000, "sample_median": 110 << 10}


def test_file_per_sample_leaves_the_job_and_the_gpu_to_a_case():
    """DESIGN_REVIEW.md §3.78 points 1, 4, and 11: the job's values, the model's on a GPU, and the
    corpus's size distribution have no default, `samples` is the submission's scale, and the reads
    Python's BufferedReader sizes are st_blksize, which the storage reports."""
    p = json.loads((FPS / "file_per_sample.ast.json").read_text())["params"]
    for k, v in FPS_DEFAULTS.items():
        assert "default" not in p[k] and p[k]["kind"] == type(v).__name__, k
    assert p["samples"].get("scale") is True
    assert {k for k, v in p.items() if "default" not in v} == set(FPS_DEFAULTS)
    for k in ("hdr_read", "inv_read"):
        assert p[k]["default"] == {"from": "st_blksize", "of": "train", "fallback": 1 << 20}, k


def test_file_per_sample_has_an_unsettled_case_of_its_old_defaults():
    """`jpeg-50m` holds the values the defaults held, each a default, said to be not measured: kind
    `unsettled`, no capture, and a lock that is current."""
    import tomllib
    case = FPS / "cases/jpeg-50m"
    rec = tomllib.loads((case / "case.toml").read_text())
    assert rec["kind"] == "unsettled" and "accelerator" not in rec
    assert rec["run"] == [{"ast": "file_per_sample", "params": "params.json"}]
    assert not (case / "captures").exists()
    doc = json.loads((case / "params.json").read_text())
    assert "not measured" in doc["doc"]
    assert doc["params"] == {k: {"default": v} for k, v in FPS_DEFAULTS.items()}
    (run,) = json.loads((case / lock.LOCK_FILE).read_text())["runs"]
    assert {k: run["params"][k] for k in FPS_DEFAULTS} == {k: {"default": v} for k, v in FPS_DEFAULTS.items()}
    assert lock.stale(case, workloads=WORKLOADS) is None
    assert "not measured" in (case / "README.md").read_text()


def test_the_example_case_of_file_per_sample_gives_every_required_value():
    """The traced example gives every value the abstract requires: the corpus kit/mkcorpus.py
    writes, and `step_time` the old default, said so (never fitted: the trace's compute is the
    stand-in's)."""
    required = {k for k, p in json.loads((FPS / "file_per_sample.ast.json").read_text())["params"].items() if "default" not in p}
    doc = json.loads((FPS / "cases/imagefolder-jpeg/params.json").read_text())
    assert required and required <= set(doc["params"])
    assert doc["params"]["step_time"] == {"default": 105_000_000} and "not fitted" in doc["doc"]
    assert doc["params"]["sample_median"] == {"default": 110 << 10}


def test_a_workload_is_not_written_over_the_script_that_authors_it(tmp_path, capsys):
    """RC5: `toy.ast.json` a link to `toy.py`: the script was replaced by its abstract."""
    script = tmp_path / "toy.py"
    script.write_text(SCRIPT, encoding="utf-8")
    (tmp_path / "toy.ast.json").symlink_to(script)
    assert cli.main([str(script)]) == 1
    assert "the same file as the script" in capsys.readouterr().err
    assert script.read_text(encoding="utf-8") == SCRIPT


@pytest.mark.parametrize("text, why", [
    (b"# \xe9\n", "not UTF-8 (byte 0xe9 at offset 2)"),
    (b"run = [\n", "not TOML: "),
    (b'run = ["toy"]\n', "no [[run]] table"),
    (b'[[run]]\nast = "toy"\nparams = 5\n', "a run is `ast = NAME`"),
    (b'accelerator = 2026-01-01\n[[run]]\nast = "toy"\nparams = "job.params.json"\n', "`accelerator` is a text"),
])
def test_a_case_that_is_no_record_is_refused_in_one_line(tmp_path, capsys, text, why):
    """RC5: each was a traceback of `aeiou-params lock`."""
    from aeiou import params
    case = _tree(tmp_path, {"job.params.json": {"params": {"batch": {"default": 4}, "step_time": {"default": 5}}}})
    (case / "case.toml").write_bytes(text)
    capsys.readouterr()
    assert params.main(["lock", str(case)]) == 1
    err = capsys.readouterr().err
    assert f"case.toml: {why}" in err and err.count("\n") == 1, err


RUN = '[[run]]\nast = "toy"\nparams = "job.params.json"\n'


@pytest.mark.parametrize("text, why", [
    (RUN + '[[constraints]]\nexpr = "param.batch <= 2"\n', "`constraints` is read by nothing: a case's constraints are [[constraint]] tables"),
    ('constraints = ["param.batch <= 2"]\n' + RUN, "`constraints` is read by nothing"),
    (RUN + '[[constrain]]\nexpr = "param.batch <= 2"\n', "`constrain` is read by nothing"),
    ('constrains = ["param.batch <= 2"]\n' + RUN, "`constrains` is read by nothing"),
    (RUN + '[[constrain]]\nexp = "param.batch <= 2"\n', "`constrain` is read by nothing"),
    (RUN + '[[contraint]]\nexpr = "param.batch <= 2"\n', "`contraint` is read by nothing"),
    (RUN + '[Constraint]\nexpr = "param.batch <= 2"\n', "`Constraint` is read by nothing"),
    (RUN + '[[runs]]\nparams = "other.json"\n', "`runs` is read by nothing"),
    (RUN + '[[runs]]\nast = "other"\n', "`runs` is read by nothing: a case's runs are [[run]] tables"),
    ('[[run]]\nast = "toy"\nparms = "job.params.json"\n', "`parms` in a [[run]] is read by nothing"),
    (RUN + 'accelerator = "h100"\n', "`accelerator` in a [[run]] is read by nothing: a run is `ast` and `params`, and an attribute of the case stands above the first [[run]]"),
])
def test_what_a_case_says_and_no_lock_would_hold_is_refused(tmp_path, capsys, text, why):
    """RC12: `[[constraints]]` for `[[constraint]]` made a lock without the criterion, and a run that
    should not pass did; a `[[run]]`'s misspelled `params` made one of the abstract's defaults."""
    from aeiou import params
    case = _tree(tmp_path, {"job.params.json": {"params": {"batch": {"default": 4}, "step_time": {"default": 5}}}})
    (case / "case.toml").write_text(text, encoding="utf-8")
    capsys.readouterr()
    assert params.main(["lock", str(case)]) == 1
    err = capsys.readouterr().err
    assert f"case.toml: {why}" in err and err.count("\n") == 1, err
    assert not (case / lock.LOCK_FILE).exists()
    # and `aeiou-build`, which makes the lock again, says so rather than pass the case over
    (case / lock.LOCK_FILE).write_text("{}", encoding="utf-8")
    assert cli.main([str(case.parents[1] / "toy.py")]) != 0
    assert why in capsys.readouterr().err


def test_a_cases_own_attributes_are_its_own(tmp_path):
    """What the catalog's vocabulary does not have is no error of a lock: a case may be a user's own."""
    case = _tree(tmp_path, {"job.params.json": {"params": {"batch": {"default": 4}, "step_time": {"default": 5}}}})
    (case / "case.toml").write_text(RUN, encoding="utf-8")
    want = _lock(case)
    (case / "case.toml").write_text('owner = "me"\nruns = 5\ntags = ["a"]\n' + RUN + '[site]\nname = "x"\n[[seen]]\non = 2027-01-01\n', encoding="utf-8")
    assert _lock(case) == want
    for top, below in [('constraints = "ext4 only"\n', ""), ("constraints = []\n", ""), ("", '[runs]\nmonday = "ok"\n'),
                       ("", '[[alert]]\nexpr = "up == 0"\n')]:
        (case / "case.toml").write_text(top + RUN + below, encoding="utf-8")
        assert _lock(case) == want, top + below


@pytest.mark.parametrize("text, why", [(b"\xe9", "not UTF-8 (byte 0xe9 at offset 0)"), (b"[" * 100_000, "nested too deeply")], ids=["latin1", "deep"])
def test_an_abstract_or_a_set_that_cannot_be_read_is_refused_by_name(tmp_path, capsys, text, why):
    from aeiou import params
    case = _tree(tmp_path, {"job.params.json": {"params": {"batch": {"default": 4}, "step_time": {"default": 5}}}})
    toy, bad = str(case.parents[1] / "toy.ast.json"), tmp_path / "bad.json"
    bad.write_bytes(text)
    capsys.readouterr()
    assert params.main(["check", toy, str(bad)]) == 1
    assert f"bad.json: {why}" in capsys.readouterr().out
    assert params.main(["defaults", str(bad)]) == 2
    assert "bad.json: not an abstract (" + why.partition(" (")[0] in capsys.readouterr().err


def test_a_build_names_the_committed_file_it_cannot_read(tmp_path, capsys):
    """RC5: `aeiou-build --check` over an abstract that is not JSON, and the relock of a case whose lock is
    not text, ended in a traceback, the scripts and cases after them not looked at."""
    case = _tree(tmp_path, {"job.params.json": {"params": {"batch": {"default": 4}, "step_time": {"default": 5}}}})
    mech = case.parents[1]
    (case / lock.LOCK_FILE).write_bytes(b"\xe9")
    assert cli.main([str(mech / "toy.py")]) == 0
    assert (case / lock.LOCK_FILE).read_bytes().startswith(b"{")
    (mech / "toy.ast.json").write_text('{"ast":')
    capsys.readouterr()
    assert cli.main([str(mech / "toy.py"), "--check"]) == 1
    assert "FAIL toy.py: " in capsys.readouterr().err

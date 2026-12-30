"""The builder's wheel, as a release ships it (.github/workflows/release.yml): built, unpacked, and used from a
directory outside any checkout. Until 2026-12-29 it held no schema, so its `aeiou-build` could build nothing."""
import os
import pathlib
import subprocess
import sys
import zipfile

BUILDER = pathlib.Path(__file__).resolve().parent.parent
SCHEMA = BUILDER.parent / "schema"

TINY = """from aeiou import Workload, const
w = Workload('tiny')
n = w.param('n', 10)
ds = w.dataset('d', pattern='d/{id}', layout='whole', access='map', count=n, size=const(1), seed=1)
with w.actor('a') as a:
    a.stat(a.let('f', ds.pick()))
"""


def test_the_wheel_authors_outside_a_checkout(tmp_path):
    subprocess.run(["uv", "build", "-q", "--wheel", "-o", str(tmp_path / "wheel")], cwd=BUILDER, check=True, timeout=300)
    wheel, = (tmp_path / "wheel").glob("*.whl")
    site, work = tmp_path / "site", tmp_path / "work"
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site)
    # the repository's own files, every one, and nothing a run of them left
    held = {p.relative_to(site / "aeiou" / "schema").as_posix(): p.read_bytes() for p in (site / "aeiou" / "schema").rglob("*") if p.is_file()}
    want = {p.name: p.read_bytes() for p in SCHEMA.iterdir() if p.is_file()}
    assert sorted(held) == sorted(want) and not [n for n in want if held[n] != want[n]]
    work.mkdir()
    (work / "tiny.py").write_text(TINY)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AEIOU_")}
    env["PYTHONPATH"] = str(site)

    def tool(module, *args):
        r = subprocess.run([sys.executable, "-m", f"aeiou.{module}", *args], cwd=work, env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (module, args, r.stdout + r.stderr)
        return r.stdout

    where = subprocess.run([sys.executable, "-c", "import aeiou.validate as v; print(v.__file__, v.schema_dir())"], cwd=work, env=env,
                           capture_output=True, text=True, check=True).stdout.split()
    assert where == [str(site / "aeiou" / "validate.py"), str(site / "aeiou" / "schema")]
    for flags in ([], ["--hermetic", "--twice"], ["--check"]):
        tool("cli", *flags, "tiny.py")
    assert (work / "tiny.ast.json").is_file()
    tool("params", "defaults", "tiny.ast.json", "-o", "tiny.params.json")
    tool("params", "check", "tiny.ast.json", "tiny.params.json")
    assert "`d`" in tool("catalog", "describe", "tiny.ast.json", "--no-shapes")

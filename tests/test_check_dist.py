import importlib.metadata
import importlib.util
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "check_dist.py"
    spec = importlib.util.spec_from_file_location("check_dist", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_dist"] = mod
    spec.loader.exec_module(mod)
    return mod


cd = _load()
V = "9.9.9"
GOOD_WHEEL = [
    "assayr_stats/",
    "assayr_stats/__init__.py",
    "assayr_stats/classical.py",
    "assayr_stats/py.typed",
    f"assayr_stats-{V}.dist-info/METADATA",
    f"assayr_stats-{V}.dist-info/licenses/LICENSE",
]
TOP = f"assayr_stats-{V}"
GOOD_SDIST = [
    TOP,
    f"{TOP}/PKG-INFO",
    f"{TOP}/LICENSE",
    f"{TOP}/README.md",
    f"{TOP}/pyproject.toml",
    f"{TOP}/src",
    f"{TOP}/src/assayr_stats",
    f"{TOP}/src/assayr_stats/__init__.py",
    f"{TOP}/src/assayr_stats/sequential.py",
    f"{TOP}/src/assayr_stats/py.typed",
]
GOOD_META = (
    f"Metadata-Version: 2.4\nName: assayr-stats\nVersion: {V}\n"
    "License-Expression: Apache-2.0\nRequires-Python: >=3.12\n\nbody\n"
)


def test_project_version_reads_pyproject() -> None:
    version = cd.project_version()
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert version == importlib.metadata.version("assayr-stats")


def test_check_tag() -> None:
    assert cd.check_tag("v1.2.3", "1.2.3") == []
    assert cd.check_tag("1.2.3", "1.2.3")
    assert cd.check_tag("v1.2.4", "1.2.3")


def test_wheel_problems() -> None:
    assert cd.wheel_problems(GOOD_WHEEL, V) == []
    for extra in ("tests/test_x.py", "scripts/run.py", ".env", "assayr_stats/a.csv"):
        assert cd.wheel_problems([*GOOD_WHEEL, extra], V) == [f"wheel holds {extra}"]
    lacks = ["wheel lacks assayr_stats/__init__.py"]
    assert cd.wheel_problems(GOOD_WHEEL[2:], V) == lacks
    # a dist-info folder for another version is not this wheel's metadata
    assert cd.wheel_problems([*GOOD_WHEEL, "assayr_stats-0.0.1.dist-info/X"], V)


def test_sdist_problems() -> None:
    assert cd.sdist_problems(GOOD_SDIST, V) == []
    assert cd.sdist_problems([*GOOD_SDIST, f"{TOP}/pyproject.toml.orig"], V) == []
    assert cd.sdist_problems([*GOOD_SDIST, f"{TOP}/src/pyproject.toml.orig"], V)
    for extra in ("tests/test_x.py", "docs/a.md", "uv.lock", ".env", "src/other.py"):
        name = f"{TOP}/{extra}"
        assert cd.sdist_problems([*GOOD_SDIST, name], V) == [f"sdist holds {name}"]
    missing = [n for n in GOOD_SDIST if not n.endswith("__init__.py")]
    assert cd.sdist_problems(missing, V)


def test_metadata_problems() -> None:
    assert cd.metadata_problems(GOOD_META, V) == []
    bad = GOOD_META.replace("Apache-2.0", "MIT").replace(f"Version: {V}", "Version: 1")
    assert len(cd.metadata_problems(bad, V)) == 2


def _write_dist(dist: Path, wheel: list[str], sdist: list[str]) -> None:
    dist.mkdir()
    with zipfile.ZipFile(dist / f"assayr_stats-{V}-py3-none-any.whl", "w") as z:
        for n in wheel:
            if not n.endswith("/"):
                z.writestr(n, GOOD_META if n.endswith("METADATA") else "")
    src = dist.parent / "sdist-src"
    with tarfile.open(dist / f"{TOP}.tar.gz", "w:gz") as t:
        for n in sdist:
            p = src / n
            p.parent.mkdir(parents=True, exist_ok=True)
            if n in (TOP, f"{TOP}/src", f"{TOP}/src/assayr_stats"):
                p.mkdir(parents=True, exist_ok=True)
            else:
                p.write_text("")
            t.add(p, arcname=n, recursive=False)


def test_check_dist_on_files(tmp_path: Path) -> None:
    good = tmp_path / "good"
    _write_dist(good, GOOD_WHEEL, GOOD_SDIST)
    assert cd.check_dist(good, V) == []
    assert cd.check_dist(good, "1.0.0")  # wrong version: names do not match

    bad = tmp_path / "bad" / "dist"
    bad.parent.mkdir()
    _write_dist(bad, [*GOOD_WHEEL, "tests/data.csv"], [*GOOD_SDIST, f"{TOP}/.env"])
    (bad / "notes.txt").write_text("")
    assert sorted(cd.check_dist(bad, V)) == sorted(
        [
            f"unexpected file in {bad}: notes.txt",
            "wheel holds tests/data.csv",
            f"sdist holds {TOP}/.env",
        ]
    )


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv to build")
def test_real_build_holds_only_the_library(tmp_path: Path) -> None:
    out = tmp_path / "dist"
    subprocess.run(
        ["uv", "build", "--out-dir", str(out), str(ROOT)],
        check=True,
        capture_output=True,
    )
    assert cd.check_dist(out, cd.project_version()) == []
    tag = f"v{cd.project_version()}"
    assert cd.main([str(out), "--tag", tag]) == 0
    assert cd.main([str(out), "--tag", "v0.0.0"]) == 1

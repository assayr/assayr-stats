"""Check a built wheel and sdist before they are published.

Both must hold only the library: the package source under ``assayr_stats/``,
its metadata, README, LICENSE and pyproject.toml (and in the sdist
pyproject.toml.orig, which newer uv_build versions add). Tests, scripts, docs,
lock files and anything else fail the check. The release tag must match the
version in pyproject.toml and in the built metadata.

Usage:
    uv run python scripts/check_dist.py dist [--tag v0.2.0]
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import tomllib
import zipfile
from email.parser import HeaderParser
from pathlib import Path

PACKAGE = "assayr_stats"
NAME = "assayr-stats"
ROOT = Path(__file__).resolve().parents[1]
_SOURCE = re.compile(rf"{PACKAGE}/([a-z_]+\.py|py\.typed)")


def project_version(pyproject: Path = ROOT / "pyproject.toml") -> str:
    """The ``version`` in pyproject.toml."""
    with pyproject.open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def check_tag(tag: str, version: str) -> list[str]:
    """Problems with a release tag: it must be ``v`` followed by the version."""
    if tag != f"v{version}":
        return [f"tag {tag!r} does not match version {version!r} (want 'v{version}')"]
    return []


def wheel_problems(names: list[str], version: str) -> list[str]:
    """Members of a wheel that are not the library or its metadata."""
    info = f"{PACKAGE}-{version}.dist-info/"
    bad = []
    for name in names:
        if name.endswith("/"):
            continue
        if _SOURCE.fullmatch(name) or name.startswith(info):
            continue
        bad.append(f"wheel holds {name}")
    if f"{PACKAGE}/__init__.py" not in names:
        bad.append(f"wheel lacks {PACKAGE}/__init__.py")
    return bad


def sdist_problems(names: list[str], version: str) -> list[str]:
    """Members of an sdist that are not the library, README, LICENSE or metadata."""
    top = f"{PACKAGE}-{version}"
    allowed = {f"{top}/{f}" for f in ("PKG-INFO", "LICENSE", "README.md")}
    allowed |= {f"{top}/pyproject.toml", top, f"{top}/src", f"{top}/src/{PACKAGE}"}
    # Newer uv_build normalises pyproject.toml in the sdist and keeps the
    # project's own file beside it as pyproject.toml.orig.
    allowed.add(f"{top}/pyproject.toml.orig")
    bad = []
    for name in names:
        name = name.rstrip("/")
        if name in allowed:
            continue
        rest = name.removeprefix(f"{top}/src/")
        if rest != name and _SOURCE.fullmatch(rest):
            continue
        bad.append(f"sdist holds {name}")
    if f"{top}/src/{PACKAGE}/__init__.py" not in names:
        bad.append(f"sdist lacks {top}/src/{PACKAGE}/__init__.py")
    return bad


def metadata_problems(metadata: str, version: str) -> list[str]:
    """Problems with a wheel's METADATA: name, version, licence and Python."""
    meta = HeaderParser().parsestr(metadata)
    want = {
        "Name": NAME,
        "Version": version,
        "License-Expression": "Apache-2.0",
        "Requires-Python": ">=3.12",
    }
    return [
        f"METADATA {key} is {meta.get(key)!r}, want {value!r}"
        for key, value in want.items()
        if meta.get(key) != value
    ]


def check_dist(dist: Path, version: str) -> list[str]:
    """Every problem with the one wheel and one sdist in ``dist``."""
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    want_wheel = f"{PACKAGE}-{version}-py3-none-any.whl"
    want_sdist = f"{PACKAGE}-{version}.tar.gz"
    if [p.name for p in wheels] != [want_wheel]:
        return [f"want exactly {want_wheel}, found {[p.name for p in wheels]}"]
    if [p.name for p in sdists] != [want_sdist]:
        return [f"want exactly {want_sdist}, found {[p.name for p in sdists]}"]
    # uv build writes a .gitignore into its output folder; the release
    # workflow deletes it before upload.
    others = sorted(
        p.name
        for p in dist.iterdir()
        if p not in (wheels[0], sdists[0]) and p.name != ".gitignore"
    )
    problems = [f"unexpected file in {dist}: {n}" for n in others]
    with zipfile.ZipFile(wheels[0]) as z:
        problems += wheel_problems(z.namelist(), version)
        meta = z.read(f"{PACKAGE}-{version}.dist-info/METADATA").decode()
        problems += metadata_problems(meta, version)
    with tarfile.open(sdists[0]) as t:
        problems += sdist_problems(t.getnames(), version)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dist", type=Path)
    parser.add_argument("--tag", help="release tag, for example v0.2.0")
    args = parser.parse_args(argv)
    version = project_version()
    problems = check_tag(args.tag, version) if args.tag else []
    problems += check_dist(args.dist, version)
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    if not problems:
        print(f"{NAME} {version}: wheel and sdist hold only the library")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

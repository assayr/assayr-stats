"""The README's examples run and print what the README says they print."""

import doctest
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_examples() -> None:
    result = doctest.testfile(str(README), module_relative=False, verbose=False)
    assert result.attempted >= 20
    assert result.failed == 0


def test_readme_covers_every_public_module() -> None:
    text = README.read_text()
    package = README.parent / "src" / "assayr_stats"
    modules = sorted(p.stem for p in package.glob("*.py") if p.stem != "__init__")
    assert modules == ["classical", "ppi", "sequential", "stratified"]
    for name in modules:
        assert f"## `assayr_stats.{name}`" in text
        assert f"docs/simulations/{name}.md" in text

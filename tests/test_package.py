import assayr_stats


def test_package_exposes_version() -> None:
    assert isinstance(assayr_stats.__version__, str)
    assert assayr_stats.__version__

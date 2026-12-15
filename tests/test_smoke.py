import importlib.metadata


def test_package_is_installed() -> None:
    assert importlib.metadata.version("rag-eval-lab") == "0.1.0"

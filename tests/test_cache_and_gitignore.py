"""Tests for the read cache and gitignore matching."""

import pathlib
import re
import tempfile

from nanocode import gitignore
from nanocode.cache import cache_size, clear_cache, invalidate_cache, read_text_cached


def _tmpfile(content="hello"):
    d = pathlib.Path(tempfile.mkdtemp())
    p = d / "f.txt"
    p.write_text(content)
    return p


def test_read_cache_returns_identical_content():
    clear_cache()
    p = _tmpfile()
    assert read_text_cached(str(p)) == "hello"
    assert read_text_cached(str(p)) == "hello"


def test_cache_stat_validated_after_external_write():
    clear_cache()
    p = _tmpfile("one")
    assert read_text_cached(str(p)) == "one"
    # External write changes mtime/size -> cache key changes -> fresh read.
    p.write_text("two")
    assert read_text_cached(str(p)) == "two"


def test_invalidate_cache():
    clear_cache()
    p = _tmpfile("one")
    read_text_cached(str(p))
    assert cache_size() == 1
    invalidate_cache(str(p))
    assert cache_size() == 0


def test_clear_cache():
    clear_cache()
    p = _tmpfile()
    read_text_cached(str(p))
    assert cache_size() == 1
    clear_cache()
    assert cache_size() == 0


def test_gitignore_matching():
    rules = (
        gitignore.Rule(re.compile(r"(?:^|/)[^/]*\.log$")),
        gitignore.Rule(re.compile(r"^build(?:/.*)?$")),
    )
    assert gitignore.is_ignored("a/b/x.log", list(rules))
    assert gitignore.is_ignored("build/out.js", list(rules))
    assert not gitignore.is_ignored("src/main.py", list(rules))


def test_gitignore_load_from_file():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / ".gitignore").write_text("*.pyc\n# comment\nbuild/\n")
    rules = gitignore.load_gitignore_rules(str(d))
    assert gitignore.is_ignored("lib/utils.pyc", rules)
    assert gitignore.is_ignored("build/", rules)
    assert not gitignore.is_ignored("lib/utils.py", rules)


def test_gitignore_negation():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / ".gitignore").write_text("*.log\n!keep.log\n")
    rules = gitignore.load_gitignore_rules(str(d))
    assert gitignore.is_ignored("x.log", rules)
    assert not gitignore.is_ignored("keep.log", rules)
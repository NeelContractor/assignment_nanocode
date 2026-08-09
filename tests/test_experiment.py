"""Tests for score-gated experiment primitives."""

from pathlib import Path

from nanocode.experiment import (
    Verification,
    WorkspaceSnapshot,
    is_improvement,
    run_verification,
)


def test_run_verification_parses_score(tmp_path):
    script = tmp_path / "v.sh"
    script.write_text("echo NANOCODE_SCORE=42\n")
    result = run_verification(f"bash {script}")
    assert result.passed is True
    assert result.score == 42.0


def test_run_verification_failure_has_no_score():
    result = run_verification("echo failed 1>&2; exit 1")
    assert result.passed is False
    assert result.score is None


def test_run_verification_pass_without_score():
    result = run_verification("echo ok")
    assert result.passed is True
    assert result.score is None


def test_run_verification_timeout(tmp_path):
    result = run_verification("sleep 5", timeout=1)
    assert result.passed is False
    assert "timed out" in result.output


def test_is_improvement_score_gate():
    base = Verification(True, "", 40.0)
    assert is_improvement(Verification(True, "", 50.0), base)
    assert not is_improvement(Verification(True, "", 40.0), base)
    assert not is_improvement(Verification(True, "", 30.0), base)
    assert not is_improvement(Verification(False, "", 99.0), base)


def test_is_improvement_min_delta():
    base = Verification(True, "", 40.0)
    assert is_improvement(Verification(True, "", 46.0), base, min_delta=5.0)
    assert not is_improvement(Verification(True, "", 45.0), base, min_delta=5.0)


def test_snapshot_captures_and_restores(tmp_path):
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("v1")
    snap = WorkspaceSnapshot(tmp_path)

    tracked.write_text("v2")
    (tmp_path / "new.txt").write_text("x")

    assert snap.changed_files() == ["new.txt", "tracked.txt"]
    snap.restore()
    assert tracked.read_text() == "v1"
    assert not (tmp_path / "new.txt").exists()


def test_snapshot_allowed_files_scoped(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("1")
    b.write_text("2")

    snap = WorkspaceSnapshot(tmp_path, allowed_files=("a.txt",))
    b.write_text("changed")
    assert snap.changed_files() == []
    snap.restore()
    assert b.read_text() == "changed"
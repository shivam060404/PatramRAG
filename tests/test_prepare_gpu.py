"""Offline access-control tests only. No model calls."""

from types import SimpleNamespace
from unittest.mock import Mock

from scripts.prepare_gpu import EMBEDDING, MODEL, REV, check_access


def test_independent_access_and_safe_errors():
    api = Mock()
    api.model_info.side_effect = [
        SimpleNamespace(sha=REV),
        SimpleNamespace(sha="a" * 40),
    ]
    api.auth_check.side_effect = [PermissionError("sensitive details"), None]
    result = check_access(api, {})
    assert not result[MODEL]["verified"]
    assert "sensitive" not in str(result)
    assert result[EMBEDDING] == dict(verified=True, revision="a" * 40)


def test_pinned_revisions_cannot_drift():
    api = Mock()
    api.model_info.return_value = SimpleNamespace(sha="f" * 40)
    result = check_access(api, {EMBEDDING: "a" * 40})
    assert not any(r["verified"] for r in result.values())
    api.model_info.assert_called_with(EMBEDDING, revision="a" * 40)
    api.auth_check.assert_not_called()

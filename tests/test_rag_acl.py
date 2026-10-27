
import pytest

from voiceforge.rag.acl import build_acl_filter


def test_single_principal():
    result = build_acl_filter(["user-123"])

    assert result == (
        "allowed_principals/any(p: p eq 'user-123')"
    )


def test_multiple_principals():
    result = build_acl_filter(
        ["user-123", "group-456"]
    )

    assert result == (
        "allowed_principals/any(p: "
        "p eq 'group-456' or p eq 'user-123')"
    )


def test_empty_principals_denied():
    with pytest.raises(PermissionError):
        build_acl_filter([])


def test_invalid_principal_denied():
    with pytest.raises(ValueError):
        build_acl_filter(["user-123", ""])


def test_duplicate_principals():
    result = build_acl_filter(
        ["user-123", "user-123"]
    )

    assert result == (
        "allowed_principals/any(p: p eq 'user-123')"
    )


def test_special_character_escaping():
    result = build_acl_filter(["team'oai"])

    assert result == (
        "allowed_principals/any(p: p eq 'team''oai')"
    )

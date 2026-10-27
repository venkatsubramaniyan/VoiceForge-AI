
from collections.abc import Sequence


def build_acl_filter(
    authorized_principals: Sequence[str],
) -> str:
    """
    Build an Azure AI Search ACL filter.

    The principals must come from a trusted backend
    authorization service, never directly from the
    customer's request.
    """

    if not authorized_principals:
        raise PermissionError(
            "No authorized principals available"
        )

    if any(
        not isinstance(principal, str)
        or not principal.strip()
        for principal in authorized_principals
    ):
        raise ValueError("Invalid authorized principal")

    # Deduplicate while preserving deterministic ordering.
    principals = sorted(set(authorized_principals))

    # Escape single quotes for OData string literals.
    conditions = [
        "p eq '" + principal.replace("'", "''") + "'"
        for principal in principals
    ]

    return (
        "allowed_principals/any(p: "
        + " or ".join(conditions)
        + ")"
    )

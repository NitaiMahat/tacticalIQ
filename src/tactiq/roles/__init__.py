"""Permutation-invariant Hungarian role matching and centroid-bias diagnostics."""

from tactiq.roles.centroid_bias import (
    CentroidBiasRow,
    evaluate_centroid_and_role_stability,
)
from tactiq.roles.matching import (
    RoleAssignmentMetadata,
    RoleAssignmentResult,
    RoleTemplate,
    assign_roles,
    fit_role_template,
)

__all__ = [
    "CentroidBiasRow",
    "RoleAssignmentMetadata",
    "RoleAssignmentResult",
    "RoleTemplate",
    "assign_roles",
    "evaluate_centroid_and_role_stability",
    "fit_role_template",
]

"""The CI regression gate: metrics must not fall below a stored baseline (ADR-027)."""

from collections.abc import Mapping

TOLERANCE = 0.02  # about one question of the 52 in golden v1


def find_regressions(
    means: Mapping[str, float], baseline: Mapping[str, float], tolerance: float = TOLERANCE
) -> list[str]:
    """One message per baseline metric that dropped by more than the tolerance."""
    return [
        f"{name} is {means[name]:.4f}, more than {tolerance} below the baseline {expected:.4f}"
        for name, expected in baseline.items()
        if means[name] < expected - tolerance
    ]

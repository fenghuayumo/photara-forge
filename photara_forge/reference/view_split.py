"""Deterministic optimization / held-out splits over loaded reference views.

The split is deliberately explicit: callers name the views that must be held
out.  Both returned mappings preserve the order of the input mapping, and the
loaded views (including their cameras and image arrays) are shared without
being modified.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from photara_forge.reference.bundle import LoadedViewData


@dataclass(frozen=True)
class ViewSplit:
    """A read-only view of an optimization/held-out partition."""

    optimization: dict[str, LoadedViewData]
    held_out: dict[str, LoadedViewData]

    @property
    def optimization_names(self) -> list[str]:
        return list(self.optimization)

    @property
    def held_out_names(self) -> list[str]:
        return list(self.held_out)


def split_reference_views(
    views: Mapping[str, LoadedViewData],
    held_out_names: Iterable[str],
) -> ViewSplit:
    """Partition ``views`` by explicit held-out camera names.

    * Names must be unique and must exist in ``views``.
    * At least one held-out and one optimization view are required.
    * Both mappings preserve the input mapping's order.
    * No view, camera, or image array is mutated.
    """

    if not isinstance(views, Mapping):
        raise TypeError("views must be a mapping of view name to LoadedViewData")
    if not views:
        raise ValueError("reference views must not be empty")

    if isinstance(held_out_names, str):
        raise ValueError("held-out views must be a sequence of names, not a string")
    names = list(held_out_names)
    if not names:
        raise ValueError("at least one held-out view name is required")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("held-out view names must be non-empty strings")

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in names:
        if name in seen:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(
            "duplicate held-out view name(s): " + ", ".join(sorted(set(duplicates)))
        )

    unknown = [name for name in names if name not in views]
    if unknown:
        raise ValueError(
            "unknown held-out view name(s): " + ", ".join(unknown)
        )

    held_out_set = set(names)
    optimization = {
        name: view for name, view in views.items() if name not in held_out_set
    }
    held_out = {name: view for name, view in views.items() if name in held_out_set}
    if not optimization:
        raise ValueError(
            "held-out split leaves no optimization views; "
            "hold out fewer than all reference views"
        )
    if not held_out:  # defensive; the explicit name list is already non-empty
        raise ValueError("held-out split contains no views")
    return ViewSplit(optimization=optimization, held_out=held_out)

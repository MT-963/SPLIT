"""Leave-one-family-out folds and the persisted processing-class mapping."""
from __future__ import annotations

from dataclasses import dataclass

FAMILIES = ("F1", "F2", "F3", "F4", "F5")
REFERENCE = "reference"


class FoldError(ValueError):
    pass


@dataclass(frozen=True)
class Fold:
    held_out: str
    omit: tuple[str, ...] = ()

    def __post_init__(self):
        if self.held_out not in FAMILIES:
            raise FoldError(f"unknown held-out family {self.held_out!r}")
        bad = [f for f in self.omit if f not in FAMILIES or f == self.held_out]
        if bad or len(set(self.omit)) != len(self.omit):
            raise FoldError(f"processing.omit={list(self.omit)} must be distinct seen families")
        if not self.seen:
            raise FoldError("no seen family left")

    @property
    def seen(self) -> tuple[str, ...]:
        return tuple(f for f in FAMILIES if f != self.held_out and f not in self.omit)

    @property
    def label(self) -> str:
        base = f"LOFO-{self.held_out}"
        return base if not self.omit else f"{base}-REDUCED-without-{'+'.join(self.omit)}"

    @property
    def class_map(self) -> dict[str, int]:
        """reference + seen families -> contiguous ids. The held-out family is absent by design."""
        return {name: i for i, name in enumerate((REFERENCE, *self.seen))}

    def class_index(self, family: str) -> int:
        try:
            return self.class_map[family]
        except KeyError:
            raise FoldError(f"family {family!r} is not a known processing class in {self.label}; "
                            "it must stay 'unknown'") from None

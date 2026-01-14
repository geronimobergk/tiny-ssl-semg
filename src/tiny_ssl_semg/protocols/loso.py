"""Leave-one-subject-out alias."""

from __future__ import annotations

from dataclasses import dataclass, field

from .loso_cross_subject import LeaveOneSubjectOutCrossSubject


@dataclass(frozen=True)
class LeaveOneSubjectOut(LeaveOneSubjectOutCrossSubject):
    name: str = field(default="loso", init=False)

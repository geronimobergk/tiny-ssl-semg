"""Evaluation protocol definitions."""

from .loso import LeaveOneSubjectOut
from .loso_cross_subject import LeaveOneSubjectOutCrossSubject
from .subject_adaptation import SubjectAdaptation

__all__ = [
    "LeaveOneSubjectOut",
    "LeaveOneSubjectOutCrossSubject",
    "SubjectAdaptation",
]

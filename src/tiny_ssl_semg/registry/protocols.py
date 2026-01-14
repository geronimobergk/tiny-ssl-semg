"""Protocol registry."""

from __future__ import annotations

from typing import Dict, Type

from tiny_ssl_semg.protocols.base import Protocol
from tiny_ssl_semg.protocols.loso import LeaveOneSubjectOut
from tiny_ssl_semg.protocols.loso_cross_subject import LeaveOneSubjectOutCrossSubject
from tiny_ssl_semg.protocols.subject_adaptation import SubjectAdaptation

PROTOCOLS: Dict[str, Type[Protocol]] = {
    "loso": LeaveOneSubjectOut,
    "loso_cross_subject": LeaveOneSubjectOutCrossSubject,
    "subject_adaptation": SubjectAdaptation,
}

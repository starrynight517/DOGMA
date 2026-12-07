from __future__ import annotations

from dogma.evidence.base import EvidenceRecord


def evidence_conflicts(
    records: list[EvidenceRecord], threshold: float = 0.45
) -> tuple[float, dict[str, list[str]]]:
    """Find strongly disagreeing evidence pairs and their worst weighted gap."""

    maximum = 0.0
    conflicts: dict[str, list[str]] = {record.evidence_type: [] for record in records}
    for index, left in enumerate(records):
        for right in records[index + 1 :]:
            difference = abs(left.normalized_score - right.normalized_score)
            # Confidence in both records scales the reported conflict severity.
            score = left.reliability_mean * right.reliability_mean * difference
            maximum = max(maximum, score)
            if difference >= threshold:
                conflicts[left.evidence_type].append(right.evidence_type)
                conflicts[right.evidence_type].append(left.evidence_type)
    return maximum, conflicts

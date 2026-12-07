"""Core records for attaching heterogeneous evidence to candidate edges."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvidenceRecord:
    """One scored observation with its reliability and provenance metadata."""

    evidence_type: str
    raw_score: float
    normalized_score: float
    reliability_alpha: float
    reliability_beta: float
    outlier_prior: float
    time_scale: str
    source_asset: str
    visibility_reason: str = "observed"
    was_used_for_training: bool = True
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def reliability_mean(self) -> float:
        return self.reliability_alpha / (self.reliability_alpha + self.reliability_beta)


@dataclass
class CandidateEdge:
    """A directed candidate relation with at most one record per evidence type."""

    src: int
    dst: int
    relation_type: str
    condition: str
    source_time: float | None = None
    target_time: float | None = None
    evidence: list[EvidenceRecord] = field(default_factory=list)

    def add(self, record: EvidenceRecord) -> None:
        """Add evidence, retaining the strongest duplicate of the same type."""

        for index, existing in enumerate(self.evidence):
            if existing.evidence_type != record.evidence_type:
                continue
            existing_mutual = bool(existing.metadata.get("mutual", False))
            record_mutual = bool(record.metadata.get("mutual", False))
            # Mutual support and raw score break normalized-score ties.
            rank = (record.normalized_score, record_mutual, record.raw_score)
            existing_rank = (
                existing.normalized_score,
                existing_mutual,
                existing.raw_score,
            )
            if rank > existing_rank:
                self.evidence[index] = record
            return
        self.evidence.append(record)

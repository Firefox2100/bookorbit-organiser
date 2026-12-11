from __future__ import annotations

import unittest

from bookorbit_organiser.reconciliation import (
    CandidateAssessment, FieldSource, FinalMetadata, ReconciliationProposal,
    _ground_candidate_sources, _merge_field_sources, reconciliation_status, validate_reconciliation,
)


class ReconciliationTests(unittest.TestCase):
    def test_ready_requires_correct_edition_and_resolved_sources(self) -> None:
        proposal = ReconciliationProposal(
            candidate_assessments=[CandidateAssessment(
                candidate_ref="candidate-1", verdict="correct_edition", confidence=0.98,
            )],
            metadata=FinalMetadata(
                title="Synthetic Title", authors=["Synthetic Author"], isbn13="9780000000002",
            ),
            field_sources=[
                FieldSource(field="title", candidate_refs=["candidate-1"], uses_local_proposal=True, confidence=0.98, reason="Agrees"),
                FieldSource(field="authors", candidate_refs=["candidate-1"], uses_local_proposal=True, confidence=0.98, reason="Agrees"),
                FieldSource(field="isbn13", candidate_refs=["candidate-1"], confidence=0.9, reason="Edition record"),
            ],
        )
        errors = validate_reconciliation(proposal, 1)
        self.assertEqual(errors, [])
        self.assertEqual(reconciliation_status(proposal, [{}], errors), "ready")

    def test_wrong_candidate_cannot_supply_metadata(self) -> None:
        proposal = ReconciliationProposal(
            candidate_assessments=[CandidateAssessment(
                candidate_ref="candidate-1", verdict="wrong_book", confidence=0.9,
            )],
            metadata=FinalMetadata(title="Wrong Title", authors=["Wrong Author"]),
            field_sources=[
                FieldSource(field="title", candidate_refs=["candidate-1"], confidence=0.8, reason="Invalid source"),
                FieldSource(field="authors", candidate_refs=["candidate-1"], confidence=0.8, reason="Invalid source"),
            ],
        )
        errors = validate_reconciliation(proposal, 1)
        self.assertTrue(any("not accepted" in error for error in errors))
        self.assertEqual(reconciliation_status(proposal, [{}], errors), "review")

    def test_no_candidates_is_no_match(self) -> None:
        proposal = ReconciliationProposal(
            candidate_assessments=[], metadata=FinalMetadata(), field_sources=[],
            review_reasons=["No candidates"],
        )
        self.assertEqual(reconciliation_status(proposal, [], []), "no_match")

    def test_low_confidence_correct_edition_requires_review(self) -> None:
        proposal = ReconciliationProposal(
            candidate_assessments=[CandidateAssessment(
                candidate_ref="candidate-1", verdict="correct_edition", confidence=0.8,
            )],
            metadata=FinalMetadata(title="Synthetic Title", authors=["Synthetic Author"]),
            field_sources=[
                FieldSource(field="title", uses_local_proposal=True, confidence=0.9, reason="Local"),
                FieldSource(field="authors", uses_local_proposal=True, confidence=0.9, reason="Local"),
            ],
        )
        self.assertEqual(reconciliation_status(proposal, [{}], []), "review")

    def test_duplicate_field_sources_are_merged(self) -> None:
        proposal = ReconciliationProposal(
            candidate_assessments=[], metadata=FinalMetadata(),
            field_sources=[
                FieldSource(field="title", uses_local_proposal=True, confidence=0.9, reason="Local"),
                FieldSource(field="title", candidate_refs=["candidate-1"], confidence=0.8, reason="Provider"),
            ],
        )
        merged = _merge_field_sources(proposal).field_sources
        self.assertEqual(len(merged), 1)
        self.assertTrue(merged[0].uses_local_proposal)
        self.assertEqual(merged[0].candidate_refs, ["candidate-1"])

    def test_exact_candidate_values_are_grounded_deterministically(self) -> None:
        proposal = ReconciliationProposal(
            candidate_assessments=[CandidateAssessment(
                candidate_ref="candidate-1", verdict="correct_edition", confidence=0.9,
            )],
            metadata=FinalMetadata(isbn13="9780000000002", pageCount=123),
            field_sources=[
                FieldSource(field="isbn13", confidence=0.8, reason="Provider"),
                FieldSource(field="pageCount", confidence=0.8, reason="Provider"),
            ],
        )
        grounded = _ground_candidate_sources(proposal, [{"isbn13": "9780000000002", "pageCount": 123}])
        self.assertEqual(grounded.field_sources[0].candidate_refs, ["candidate-1"])
        self.assertEqual(grounded.field_sources[1].candidate_refs, ["candidate-1"])

    def test_unknown_candidate_references_are_removed(self) -> None:
        proposal = ReconciliationProposal(
            candidate_assessments=[CandidateAssessment(
                candidate_ref="candidate-1", verdict="correct_edition", confidence=0.9,
            )],
            metadata=FinalMetadata(title="Synthetic"),
            field_sources=[FieldSource(
                field="title", candidate_refs=["uses_local_proposal", "candidate-1"],
                uses_local_proposal=True, confidence=0.9, reason="Local and provider",
            )],
        )
        grounded = _ground_candidate_sources(proposal, [{"title": "Synthetic"}])
        self.assertEqual(grounded.field_sources[0].candidate_refs, ["candidate-1"])


if __name__ == "__main__":
    unittest.main()

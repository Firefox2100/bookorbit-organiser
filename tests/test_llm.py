from __future__ import annotations

import unittest

from pydantic import ValidationError

from bookorbit_organiser.llm import (
    FieldDecision, FieldProposal, MetadataProposal, MetadataProposalWire, StringDecision,
    StringListDecision, IntegerDecision, SeriesIndexDecision,
    REQUIRED_TEXT_FIELDS, sanitize_unknown_citations, validate_proposal_citations,
    validate_proposal_semantics,
)


class LlmProposalTests(unittest.TestCase):
    def test_accepts_known_evidence_and_passage_citations(self) -> None:
        proposal = MetadataProposal.model_construct(
            fields=[FieldProposal(
                field="title", value="Synthetic Title", confidence=0.9,
                evidence_ids=["evidence-1"], passage_ids=["passage-1"],
                brief_reason="The synthetic evidence agrees.",
            )],
            needs_human_review=False,
        )
        packet = {
            "evidence": [{"evidence_id": "evidence-1"}],
            "passages": [{"passage_id": "passage-1"}],
            "requested_fields": ["title"],
        }
        self.assertEqual(validate_proposal_citations(proposal, packet), [])

    def test_rejects_unknown_and_missing_citations(self) -> None:
        proposal = MetadataProposal.model_construct(
            fields=[
                FieldProposal(
                    field="title", value="Synthetic Title", confidence=0.5,
                    evidence_ids=["invented"], brief_reason="Synthetic test.",
                ),
                FieldProposal(
                    field="authors", value=["Synthetic Author"], confidence=0.5,
                    brief_reason="Synthetic test.",
                ),
            ],
            needs_human_review=True,
            review_reasons=["Citations need review"],
        )
        errors = validate_proposal_citations(proposal, {"evidence": [], "passages": []})
        self.assertTrue(any("unknown evidence" in error for error in errors))
        self.assertTrue(any("no citation" in error for error in errors))

    def test_requires_every_packet_field_decision(self) -> None:
        proposal = MetadataProposal.model_construct(fields=[], needs_human_review=True, review_reasons=["Unknown"])
        errors = validate_proposal_citations(
            proposal,
            {"evidence": [], "passages": [], "requested_fields": ["title", "authors"]},
        )
        self.assertEqual(errors, ["Missing requested fields: authors, title"])

    def test_duplicate_fields_fail_schema_validation(self) -> None:
        field = {
            "field": "title", "value": None, "confidence": 0,
            "evidence_ids": [], "passage_ids": [], "brief_reason": "Unknown",
        }
        with self.assertRaises(ValidationError):
            MetadataProposal(fields=[field, field], needs_human_review=True)  # type: ignore[arg-type]

    def test_sanitizes_unknown_citation_but_keeps_valid_ones(self) -> None:
        proposal = MetadataProposal.model_construct(
            fields=[FieldProposal(
                field="title", value="Synthetic Title", confidence=0.7,
                evidence_ids=["known", "invented"], brief_reason="Synthetic test.",
            )],
            needs_human_review=False,
            review_reasons=[],
        )
        sanitized, warnings = sanitize_unknown_citations(
            proposal, {"evidence": [{"evidence_id": "known", "field": "title"}], "passages": []},
        )
        self.assertEqual(sanitized.fields[0].evidence_ids, ["known"])
        self.assertTrue(sanitized.needs_human_review)
        self.assertEqual(len(warnings), 1)

    def test_sanitizes_field_irrelevant_evidence(self) -> None:
        proposal = MetadataProposal.model_construct(
            fields=[FieldProposal(
                field="authors", value=["Synthetic Author"], confidence=0.7,
                evidence_ids=["author-evidence", "title-evidence"], brief_reason="Synthetic test.",
            )],
            needs_human_review=False,
            review_reasons=[],
        )
        packet = {
            "evidence": [
                {"evidence_id": "author-evidence", "field": "authors"},
                {"evidence_id": "title-evidence", "field": "title"},
            ],
            "passages": [],
        }
        sanitized, warnings = sanitize_unknown_citations(proposal, packet)
        self.assertEqual(sanitized.fields[0].evidence_ids, ["author-evidence"])
        self.assertEqual(len(warnings), 1)

    def test_fixed_wire_schema_converts_every_field_once(self) -> None:
        wire = MetadataProposalWire(
            title=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            subtitle=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            authors=StringListDecision(value=None, confidence=0, brief_reason="Unknown"),
            publisher=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            published_date=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            published_year=IntegerDecision(value=None, confidence=0, brief_reason="Unknown"),
            original_published_year=IntegerDecision(value=None, confidence=0, brief_reason="Unknown"),
            language=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            page_count=IntegerDecision(value=None, confidence=0, brief_reason="Unknown"),
            isbn10=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            isbn13=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            series_name=StringDecision(value=None, confidence=0, brief_reason="Unknown"),
            series_index=SeriesIndexDecision(value=None, confidence=0, brief_reason="Unknown"),
            genres=StringListDecision(value=None, confidence=0, brief_reason="Unknown"),
            tags=StringListDecision(value=None, confidence=0, brief_reason="Unknown"),
            needs_human_review=True,
            review_reasons=["Synthetic test"],
        )
        proposal = wire.to_proposal()
        self.assertEqual([field.field for field in proposal.fields], list(REQUIRED_TEXT_FIELDS))

    def test_semantic_validation_rejects_bad_isbn_and_null_confidence(self) -> None:
        proposal = MetadataProposal.model_construct(
            fields=[
                FieldProposal(field="isbn13", value="9780306406158", confidence=0.8, brief_reason="Synthetic"),
                FieldProposal(field="subtitle", value=None, confidence=0.4, brief_reason="Unknown"),
            ],
            needs_human_review=True,
            review_reasons=[],
        )
        errors = validate_proposal_semantics(proposal)
        self.assertIn("isbn13: invalid checksum or length", errors)
        self.assertIn("subtitle: null value must have zero confidence", errors)


if __name__ == "__main__":
    unittest.main()

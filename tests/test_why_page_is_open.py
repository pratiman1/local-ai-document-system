from services.book_quality_state import why_open


def _page(**marks):
    return {"original_text": "Child labour.", "translated_text": "बाल श्रम।", **marks}


def test_a_clean_or_approved_page_has_nothing_to_explain():
    assert why_open(_page()) == ""
    assert why_open(_page(needs_manual_review=True, review_approved=True)) == ""


def test_a_pdf_fault_says_that_approving_does_not_clear_it():
    text = why_open(_page(pdf_problem="pdf_very_small_type", review_approved=True))
    assert "very small type" in text and "Approving does not clear this" in text


def test_other_faults_are_cleared_by_approving():
    for marks in (
        {"needs_manual_review": True, "manual_review_reason": "number_mismatch"},
        {"table_problem": "table_mismatch"},
        {"ocr_problem": "ocr_failed"},
        {"polish_status": "not_polished"},
        {"proofread_status": "not_proofread"},
    ):
        assert "then approve it" in why_open(_page(**marks))

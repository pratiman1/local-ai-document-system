"""The OCR accuracy script counts reading errors, not line ends, and reports what the confidence limit misses."""

from scripts.ocr_accuracy import error_rates, summarize


def test_line_ends_and_split_words_are_not_errors():
    assert error_rates("The boats waited pati-\nently for\nthe water.", "The boats waited patiently for the water.") == (0, 0)


def test_one_wrong_letter_and_a_lost_word_are_counted():
    cer, wer = error_rates("the old ferry man", "the old ferny")

    assert cer == 5 / 17
    assert wer == 2 / 4


def test_summary_names_missed_and_falsely_flagged_pages():
    def row(cer, confidence, flagged):
        return {"damage": "blur", "cer": cer, "wer": cer, "confidence": confidence, "flagged": flagged}

    text = summarize([row(0.2, 96.0, False), row(0.3, 40.0, True), row(0.0, 60.0, True)])

    assert "misses 1 of 2 badly read pages" in text
    assert "flags 1 of 1 well read pages" in text
    assert "Highest confidence of a missed bad page: 96.0." in text

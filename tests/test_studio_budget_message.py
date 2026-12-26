import pytest

from services.studio_background_pipeline import _no_answer_message

OFFLINE = "Local LLM is disabled / AI Polishing is offline (configure DigitalOcean Inference). [cloud AI: {}]"


@pytest.mark.parametrize(
    "cause",
    [
        "Organization monthly AI budget cap ($5.00) reached (used $5.00)",
        "Monthly AI budget limit ($50.00) reached for `admin` (used $50.00)",
    ],
)
def test_a_used_up_budget_is_named_first(cause):
    message = _no_answer_message(184, OFFLINE.format(cause + ". Contact Admin."))
    assert cause in message and "raise it" in message
    assert "Local LLM" not in message


def test_any_other_cause_is_reported_as_it_is():
    message = _no_answer_message(3, "HTTP 402 Payment Required")
    assert "none of 3 requests" in message and "HTTP 402" in message

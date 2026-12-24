from services.job_recovery_engine import classify_failure_for_user


def test_unreachable_gpu_server_is_not_blamed_on_ai_polish():
    info = classify_failure_for_user("SSH handshake timed out on ephemeral H100 203.0.113.5.")
    assert "GPU server" in info["plain_reason"]
    assert "Ollama" not in info["plain_reason"] + info["recommended_fix"]


def test_local_ai_timeout_is_still_reported_as_ollama():
    info = classify_failure_for_user("Local LLM (ollama) timed out after 60s")
    assert "Ollama" in info["plain_reason"]

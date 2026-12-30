import services.library_history_orchestrator as orchestrator


def test_showing_a_finished_job_does_not_turn_its_pdf_into_word(tmp_path, monkeypatch):
    pdf = tmp_path / "durable_jobs" / "tenant" / "job" / "book.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"%PDF-1.4")
    asked = []

    def fake(path, fmt, **kwargs):
        asked.append(fmt)
        return {"ok": True, "bytes": path.read_bytes()}

    monkeypatch.setattr(orchestrator, "resolve_fresh_download_artifact", fake)
    out = orchestrator.resolve_job_download_bytes({"final_output_path": str(pdf)})

    assert asked == ["original"]
    assert out["pdf_bytes"] == b"%PDF-1.4"
    assert out["docx_bytes"] is None

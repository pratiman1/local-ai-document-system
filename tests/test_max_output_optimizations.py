"""
tests/test_max_output_optimizations.py
--------------------------------------
100% offline verification for Max-Output Optimizations:
1. Length-sorted batch packing in `translate_units` preserves exact original unit order.
2. Elastic batch_size / thread allocation applied cleanly in `compute_elastic_allocation`.
3. `maybe_upgrade_low_confidence_scan_with_do_vlm` skips high-confidence pages (>=65%)
   and upgrades low-confidence scans (<65%) via mocked DO VLM OCR.
4. `scripts/localai-streamlit.service` no longer hardcodes `LOCALAI_INDICTRANS_BATCH_SIZE=1`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ocr.ocr_pipeline import maybe_upgrade_low_confidence_scan_with_do_vlm
from services.admin_vault import AdminCredentialVault
from services.elastic_resource_scheduler import compute_elastic_allocation
from services.runtime_secrets import RuntimeSecretsService
from translation.base_translator import TranslationOutput
from translation.translation_pipeline import translate_units_batch


def test_01_length_sorted_batch_packing_preserves_exact_unit_order() -> None:
    units = [
        {"unit_id": "u0", "english_text": "A very long literary sentence describing the monsoon clouds gathering over the old courtyard in Delhi.", "is_translatable": True},
        {"unit_id": "u1", "english_text": "Hello.", "is_translatable": True},
        {"unit_id": "u2", "english_text": "Another medium length sentence about the agreement.", "is_translatable": True},
        {"unit_id": "u3", "english_text": "Yes.", "is_translatable": True},
        {"unit_id": "u4", "english_text": "A second very long sentence with historical context and dates in 1947.", "is_translatable": True},
    ]

    batches_seen: List[List[str]] = []

    class _OrderSpyTranslator:
        def get_name(self) -> str:
            return "spy_tr"

        def translate_batch(self, texts: List[str], source: str, target: str, max_length: int = 256) -> List[TranslationOutput]:
            batches_seen.append(list(texts))
            return [
                TranslationOutput(translated_text=f"हिंदी:{t[:12]}", source_language=source, target_language=target)
                for t in texts
            ]

    out = translate_units_batch(
        units,
        source_lang="eng",
        target_lang="hin",
        translator=_OrderSpyTranslator(),
        page_number=1,
        batch_size=2,
    )
    assert len(out) == 5
    # Exact original 0..4 order MUST be preserved even though batches were length-sorted
    assert out[0]["unit_id"] == "u0" and "A very long" in out[0]["translated_text"]
    assert out[1]["unit_id"] == "u1" and "Hello." in out[1]["translated_text"]
    assert out[3]["unit_id"] == "u3" and "Yes." in out[3]["translated_text"]
    # Short units ("Hello.", "Yes.") were packed together in one batch!
    assert any(len(b) == 2 and "Hello." in b and "Yes." in b for b in batches_seen)


def test_02_vlm_ocr_upgrade_and_systemd_unthrottled(tmp_path: Path) -> None:
    vault = AdminCredentialVault(db_path=tmp_path / "v.db", master_key_path=tmp_path / ".k")
    rts = RuntimeSecretsService(vault=vault)
    actor = SimpleNamespace(user_id="a1", tenant_id="t1", role="admin", username="admin")
    rts.save_credential(actor, key_name="do_model_access_key", value="do_vlm_test_key_1234", is_enabled=True)

    # High-confidence page (>= 65%) skips VLM with zero calls
    txt_hi, up_hi = maybe_upgrade_low_confidence_scan_with_do_vlm("Clean OCR text", 88.0, "iVBORw0=", runtime_secrets=rts)
    assert up_hi is False and txt_hi == "Clean OCR text"

    # Low-confidence page (< 65%) upgrades cleanly via DO VLM OCR
    def _mock_vlm(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Tuple[int, str, Dict[str, str]]:
        return 200, json.dumps({"choices": [{"message": {"content": "शुद्ध देवनागरी पाठ"}}]}), {}

    txt_lo, up_lo = maybe_upgrade_low_confidence_scan_with_do_vlm(
        "garbled_ocr", 42.0, "iVBORw0=", runtime_secrets=rts, transport_fn=_mock_vlm
    )
    assert up_lo is True and txt_lo == "शुद्ध देवनागरी पाठ"

    # Elastic solo turbo unlocks batch_size >= 4 on >= 4 GB free RAM
    alloc = compute_elastic_allocation(
        active_jobs_count=1,
        queued_jobs_count=0,
        metrics={"cpu_cores": 4, "total_ram_gb": 8.0, "available_ram_gb": 5.0, "ram_usage_pct": 37.5},
    )
    assert alloc["mode"] == "solo_turbo"
    assert alloc["indictrans_batch_size"] >= 4

    # systemd unit no longer pins BATCH_SIZE=1 or NUM_BEAMS=1
    svc = (_REPO_ROOT / "scripts" / "localai-streamlit.service").read_text(encoding="utf-8")
    assert "LOCALAI_INDICTRANS_BATCH_SIZE=1" not in svc
    assert "LOCALAI_INDICTRANS_NUM_BEAMS=1" not in svc
    assert "LOCALAI_ELASTIC_ENABLED=true" in svc

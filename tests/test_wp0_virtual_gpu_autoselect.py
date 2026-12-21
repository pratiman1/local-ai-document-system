from services.smart_model_selector import select_optimal_model_for_book_and_infra


def _node1_catalog():
    return [
        {"model_id": "indictrans2", "label": "IndicTrans2 200M", "ready": True},
        {"model_id": "indictrans2_1b_ct2", "label": "IndicTrans2 1B CT2", "ready": False},
        {"model_id": "indictrans2_1b", "label": "IndicTrans2 1B Flagship", "ready": True},
        {"model_id": "sarvam_translate", "label": "Sarvam-Translate", "ready": True},
    ]


def _node1_cpu_infra():
    return {
        "total_ram_gb": 7.76,
        "available_ram_gb": 6.20,  # 6.20 * 0.70 = 4.34 GB < 4.5 GB (skips 1B on pure CPU!)
        "cpu_cores": 4,
        "gpu_available": False,
        "gpu_kind": "cpu",
        "gpu_vram_gb": 0.0,
    }


def test_autoselect_uses_virtual_h100_profile_for_multipage_books():
    # Without ephemeral H100: 8 GB CPU Node 1 skips 1B (4.5 GB > 4.34 GB ceiling) and picks 200M
    cpu_pick = select_optimal_model_for_book_and_infra(
        source_lang="eng",
        target_lang="hin",
        model_catalog=_node1_catalog(),
        doc_profile={"page_count": 20},
        infra=_node1_cpu_infra(),
        ephemeral_h100_enabled=False,
    )
    assert cpu_pick["selected_model_id"] == "indictrans2"
    assert "indictrans2_1b" in cpu_pick["skipped_for_ram"]

    # With ephemeral H100 enabled: 20-page book bursts to 80 GB H100 -> picks IndicTrans2 1B Flagship!
    h100_pick = select_optimal_model_for_book_and_infra(
        source_lang="eng",
        target_lang="hin",
        model_catalog=_node1_catalog(),
        doc_profile={"page_count": 20},
        infra=_node1_cpu_infra(),
        ephemeral_h100_enabled=True,
    )
    assert h100_pick["selected_model_id"] == "indictrans2_1b"
    assert h100_pick["infra"]["gpu_available"] is True
    assert h100_pick["infra"]["gpu_vram_gb"] == 80.0
    assert h100_pick["skipped_for_ram"] == []


def test_autoselect_keeps_cpu_ram_ceiling_for_small_bypass_jobs():
    # A 1-page test job bypasses H100 and runs locally on Node 1 CPU -> must respect Node 1 RAM ceiling!
    small_pick = select_optimal_model_for_book_and_infra(
        source_lang="eng",
        target_lang="hin",
        model_catalog=_node1_catalog(),
        doc_profile={"page_count": 1},
        infra=_node1_cpu_infra(),
        ephemeral_h100_enabled=True,
    )
    assert small_pick["selected_model_id"] == "indictrans2"
    assert small_pick["infra"]["gpu_available"] is False

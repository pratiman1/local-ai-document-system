"""
translation/translation_pipeline.py
-----------------------------------
High-performance, memory-bounded document translation pipeline.
Coordinates:
1. Sentence/paragraph chunking to keep RAM strictly low.
2. Preserves page boundaries so Translated text lines up with Original text page-by-page.
3. Same-language bypass (skips translation when source == target).
4. Non-blocking QThread worker for responsive UI execution.
5. Live ETA calculation and progress tracking ("Page 12 of 400").
6. Safe cancellation preserving completed pages and periodic recovery checkpoints.
7. Automated heuristic sanity check per page and document.
"""

import gc
import json
import os
import re
import time
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable, Tuple

_SKIP_QT_HEADLESS = (
    os.environ.get("APP_EXECUTION_MODE", "").strip().lower() == "server"
    or os.environ.get("LOCALAI_NODE_ROLE", "").strip().lower() == "ephemeral_gpu_worker"
)
try:
    if _SKIP_QT_HEADLESS:
        raise ImportError("Headless server/worker mode skips PySide6")
    from PySide6.QtCore import QThread, Signal
    _HAS_PYSIDE6 = True
except ImportError:  # Headless server / worker environments without PySide6
    QThread = object  # type: ignore[misc,assignment]
    Signal = None     # type: ignore[assignment]
    _HAS_PYSIDE6 = False

from config.settings import (
    TRANSLATION_RECOVERY_INTERVAL,
    TRANSLATION_CHUNK_SIZE,
    TRANSLATION_AGREEMENT_THRESHOLD,
    RECOVERY_DIR,
    is_server_mode,
)
from services.pipeline_controller import JobCancelledByUser
from services.tenant_context import (
    CrossTenantAccessError,
    TenantJobContext,
    TenantIsolationError,
    get_current_tenant_context,
    resolve_tenant_context,
    tenant_job_scope,
)
from services.storage_manager import (
    StorageManager,
    atomic_write_json,
    path_lock,
)
from translation.base_translator import (
    Translator,
    TranslationError,
    TranslationOutput,
    TranslatorNotAvailableError,
    LanguagePairNotSupportedError,
)
from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indictrans2_mapping import (
    EXPECTED_SCRIPT_RANGES,
    get_expected_script,
    normalize_language_code,
)
from translation.translator_factory import get_translator
from translation.quality_checker import (
    evaluate_translation_sanity,
    TranslationSanityReport,
    check_hindi_quality,
    check_translation_quality,
    log_human_review_flag,
    HindiQualityReport,
    QualityIssue,
)
from translation.consistency_memory import ConsistencyMemory
from translation.router import get_language_display_name
from translation.agreement_metric import compute_agreement, AgreementResult
from translation.indic_text_processor import (
    clean_and_join_lines,
    split_into_sentences,
    clean_repetitive_phrases,
    is_section_heading,
    normalize_heading_prefix,
    postprocess_english_translation,
    audit_literal_translations,
    GlossaryManager,
    normalize_visarga_colon,
)
from translation.hindi_rules import apply_pre_editor_hindi_rules
from translation.page_joins import (
    CONTINUATION,
    give_back_joined_text,
    has_continuation,
    page_text_from_units,
    shares_a_paragraph,
    source_without_headers,
)
from translation.script_guard import (
    check_strict_script_and_latin_purity,
    enforce_segment_script_purity,
    score_translation_fluency,
    verify_target_script,
)


def chunk_text(text: str, max_chunk_chars: int = TRANSLATION_CHUNK_SIZE) -> List[str]:
    """
    Splits text into cohesive chunks (paragraphs and sentences), never exceeding
    max_chunk_chars, to ensure low memory footprint on 8 GB RAM machines.
    """
    if not text or len(text) <= max_chunk_chars:
        return [text] if text else []

    paragraphs = text.split("\n\n")
    chunks = []

    for para in paragraphs:
        para_clean = para.strip()
        if not para_clean:
            continue
        if len(para_clean) <= max_chunk_chars:
            chunks.append(para_clean)
        else:
            # Split paragraph by sentence terminators (., ?, !, or Devanagari danda ।)
            sentences = re.split(r"([.?!।]\s+)", para_clean)
            current_chunk = ""
            for s in sentences:
                if len(current_chunk) + len(s) <= max_chunk_chars:
                    current_chunk += s
                else:
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    current_chunk = s
            if current_chunk.strip():
                chunks.append(current_chunk.strip())

    return chunks if chunks else [text]


_SCHOLARLY_CITE_UNIT_RE = re.compile(
    r"^\s*(\d{1,4})\.\s*(Ibid\.?|Op\.?\s*cit\.?|Loc\.?\s*cit\.?)(.*)$",
    re.IGNORECASE,
)


def resolve_pipeline_batch_size(translator: Optional[Any] = None) -> int:
    """
    Resolves optimal neural translation batch size from hardware profile & environment
    (CTranslate2 CUDA: 256 sentences / 8192 tokens; HF CUDA: 64-128; CPU: 4).
    """
    if (
        translator is not None
        and getattr(translator, "_ct2_translator", None) is not None
        and getattr(translator, "_device", None) == "cuda"
    ):
        return 256
    env_raw = os.environ.get("LOCALAI_INDICTRANS_BATCH_SIZE")
    if env_raw:
        try:
            return max(1, min(256, int(env_raw)))
        except ValueError:
            pass
    tr_bs = getattr(translator, "_batch_size", None) if translator is not None else None
    if isinstance(tr_bs, int) and tr_bs >= 16:
        return min(128, tr_bs)
    try:
        from services.hardware_accelerator import detect_hardware_profile
        hp = detect_hardware_profile()
        if hp.get("device") == "cuda":
            return max(16, min(128, int(hp.get("recommended_batch_size") or 64)))
        return max(1, min(8, int(hp.get("recommended_batch_size") or 4)))
    except Exception:
        return 4


def _build_unit_glossary_sorted_terms(
    gm: GlossaryManager,
    norm_src: str,
    norm_tgt: str,
    profile: str,
    is_hindi_target: bool,
) -> Tuple[Dict[str, str], List[str]]:
    glossary = dict(gm.get_glossary(norm_src, norm_tgt, domain_profile=profile))
    if is_hindi_target and profile == HOSPITALITY_DOMAIN_PROFILE:
        acronym_map = {
            "PMS": "PMS (प्रॉपर्टी मैनेजमेंट सिस्टम)",
            "POS": "POS (प्वाइंट ऑफ सेल)",
            "GDS": "GDS (ग्लोबल डिस्ट्रीब्यूशन सिस्टम)",
            "CRS": "CRS (सेंट्रल रिजर्वेशन सिस्टम)",
            "OTA": "OTA (ऑनलाइन ट्रैवल एजेंट)",
            "FIT": "FIT (फ्री इंडिपेंडेंट ट्रैवलर)",
            "EDP": "EDP",
            "CIP": "CIP",
            "VIP": "VIP",
        }
        for acr, rep in acronym_map.items():
            if acr not in glossary:
                glossary[acr] = rep
    sorted_terms = sorted([k for k in glossary.keys() if k.strip()], key=lambda k: len(k), reverse=True)
    return glossary, sorted_terms


def _mask_terms_with_sorted_glossary(
    text: str,
    glossary: Dict[str, str],
    sorted_terms: List[str],
) -> Tuple[str, Dict[int, Tuple[str, str]]]:
    from translation.unified_glossary import (
        _shield_protected_spans,
        _unshield_protected_spans,
        compile_unicode_term_pattern,
        normalize_unicode_text,
    )

    t_map: Dict[int, Tuple[str, str]] = {}
    tag_vault: Dict[str, str] = {}
    counter = 0
    masked, span_vault = _shield_protected_spans(normalize_unicode_text(text))
    for term in sorted_terms:
        if not term.strip():
            continue
        pat = compile_unicode_term_pattern(term, case_sensitive=False)
        if pat.search(masked):
            matches = list(pat.finditer(masked))
            for m in reversed(matches):
                orig_matched = m.group(0)
                tag = f"⟦#{800 + counter:03d}#⟧"
                sent = f"\x00TPG{counter:04d}\x00"
                tag_vault[sent] = tag
                start, end = m.span()
                masked = masked[:start] + sent + masked[end:]
                t_map[counter] = (orig_matched, glossary[term])
                counter += 1
    for sent, tag in tag_vault.items():
        masked = masked.replace(sent, tag)
    masked = _unshield_protected_spans(masked, span_vault)
    return masked, t_map


def _is_unit_translatable(u: Dict[str, Any]) -> bool:
    is_trans = u.get("is_translatable", True)
    txt = str(u.get("english_text", "") or "").strip()
    u_type = u.get("block_type")
    is_textual_header = (
        u_type == "header"
        and bool(re.search(r"[A-Za-z]{3,}", txt))
        and not bool(re.fullmatch(r"[\sIVXLCDMivxlcdm0-9\-–—.]+", txt))
    )
    if (
        (not is_trans and not is_textual_header)
        or not txt
        or u_type in ("page_number", "footer")
        or (u_type == "header" and not is_textual_header)
    ):
        return False
    return True


def collect_window_unique_masked_units(
    window_pages: List[Dict[str, Any]],
    *,
    glossary_manager: GlossaryManager,
    source_lang: str,
    target_lang: str,
    domain_profile: str,
) -> List[str]:
    """
    Pure-CPU window preparation step (thread-safe): masks protected tokens and glossary
    terms across `window_pages`, deduplicates, and sorts ascending by subword token length.
    """
    if not window_pages:
        return []
    norm_src = normalize_language_code(source_lang) or "eng"
    norm_tgt = normalize_language_code(target_lang) or "hin"
    profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)
    is_hindi_target = (norm_tgt == "hin")

    from translation.fast_batch_scheduler import estimate_subword_tokens
    from translation.token_masker import (
        detach_fused_footnote_refs,
        mask_non_translatable_tokens,
        repair_glued_joins,
    )

    glossary, sorted_terms = _build_unit_glossary_sorted_terms(
        glossary_manager, norm_src, norm_tgt, profile, is_hindi_target
    )
    _gloss_acr_skip = {k.upper() for k in glossary if k.strip().isupper()}
    unique_masked: List[str] = []
    seen_masked: set = set()
    for pg in window_pages:
        p_units = pg.get("units") or []
        for u in p_units:
            if not _is_unit_translatable(u):
                continue
            src_txt = str(u.get("english_text") or "")
            if _SCHOLARLY_CITE_UNIT_RE.match(src_txt):
                continue
            detached_src = repair_glued_joins(detach_fused_footnote_refs(src_txt))
            nt_masked, _ = mask_non_translatable_tokens(detached_src, skip_acronyms=_gloss_acr_skip)
            m_txt, _ = _mask_terms_with_sorted_glossary(nt_masked, glossary, sorted_terms)
            if m_txt not in seen_masked:
                seen_masked.add(m_txt)
                unique_masked.append(m_txt)

    unique_masked.sort(key=estimate_subword_tokens)
    return unique_masked


def execute_window_gpu_batches(
    unique_masked: List[str],
    *,
    translator: Translator,
    source_lang: str,
    target_lang: str,
    batch_size: Optional[int] = None,
) -> Dict[str, str]:
    """Executes GPU batch inference on pre-sorted `unique_masked` units and returns `masked -> translated`."""
    if not unique_masked or not hasattr(translator, "translate_batch"):
        return {}
    norm_src = normalize_language_code(source_lang) or "eng"
    norm_tgt = normalize_language_code(target_lang) or "hin"
    eff_bs = max(1, int(batch_size if batch_size is not None else resolve_pipeline_batch_size(translator)))
    if getattr(translator, "_ct2_translator", None) is not None and getattr(translator, "_device", None) == "cuda":
        eff_bs = max(eff_bs, 512)
    out_cache: Dict[str, str] = {}
    from services.gpu_stage_profiler import record_profiler_counter

    for i in range(0, len(unique_masked), eff_bs):
        chunk = unique_masked[i : i + eff_bs]
        record_profiler_counter("stage2_primary_gpu_calls", 1)
        record_profiler_counter("stage2_primary_units", len(chunk))
        outs = translator.translate_batch(chunk, source=norm_src, target=norm_tgt, max_length=512)
        for m_in, o_val in zip(chunk, outs):
            out_cache[m_in] = str(getattr(o_val, "translated_text", o_val) or "")
    return out_cache


def prebatch_window_units(
    window_pages: List[Dict[str, Any]],
    *,
    translator: Translator,
    glossary_manager: GlossaryManager,
    source_lang: str,
    target_lang: str,
    domain_profile: str,
    batch_size: Optional[int] = None,
) -> Dict[str, str]:
    """
    Phase 2 Book-Level Multi-Page Window Batcher:
    Collects all translatable units across a window of pages (e.g. 20 pages), masks
    tokens/terms identically to `translate_units_batch`, deduplicates & length-sorts
    by subword token count, and executes 64-128 sentence GPU batches in 1-3 calls
    instead of 50+ tiny per-page calls. Returns `masked_text -> raw_translated_text`.
    """
    if not window_pages or not hasattr(translator, "translate_batch"):
        return {}
    unique_masked = collect_window_unique_masked_units(
        window_pages,
        glossary_manager=glossary_manager,
        source_lang=source_lang,
        target_lang=target_lang,
        domain_profile=domain_profile,
    )
    return execute_window_gpu_batches(
        unique_masked,
        translator=translator,
        source_lang=source_lang,
        target_lang=target_lang,
        batch_size=batch_size,
    )


def translate_units_batch(
    units: List[Dict[str, Any]],
    page_number: int,
    translator: Translator,
    glossary_manager: Optional[GlossaryManager] = None,
    consistency_memory: Optional[ConsistencyMemory] = None,
    post_editor: Optional[Any] = None,
    source_lang: str = "eng",
    target_lang: str = "hin",
    batch_size: Optional[int] = None,
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    masked_translation_cache: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """
    Translates a page's clean TranslationUnits with strict language gating and
    domain-profile isolation:
    1. Sends clean source text to IndicTrans2 in small batches of 4 to 8 units.
    2. Masks glossary terms (and hospitality acronyms ONLY when target == 'hin' and
       domain_profile == 'hospitality') with numbered placeholders (__TERM_{i}__).
    3. Restores placeholders; if any placeholder is missing, retries that single unit.
    4. Runs Hindi-only rules (hindi_rules.py, visarga normalization, Hindi post-editor)
       ONLY when target_lang == 'hin'. Runs English post-processing when target_lang == 'eng'.
    5. Validates target script honestly (never rejecting Latin output when target_lang == 'eng').
    6. Updates both unit['translated_text'] and unit['hindi_text'] without reordering or dropping units.
    """
    norm_src = normalize_language_code(source_lang) or "eng"
    norm_tgt = normalize_language_code(target_lang) or "hin"
    profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)
    is_hindi_target = (norm_tgt == "hin")
    is_english_target = (norm_tgt == "eng")

    if batch_size is None:
        batch_size = resolve_pipeline_batch_size(translator)

    gm = glossary_manager or GlossaryManager(domain_profile=profile)
    cm = consistency_memory or ConsistencyMemory(
        glossary_manager=gm,
        source_lang=norm_src,
        target_lang=norm_tgt,
        domain_profile=profile,
    )
    glossary, sorted_terms = _build_unit_glossary_sorted_terms(
        gm, norm_src, norm_tgt, profile, is_hindi_target
    )

    def mask_terms_for_unit(text: str) -> Tuple[str, Dict[int, Tuple[str, str]]]:
        return _mask_terms_with_sorted_glossary(text, glossary, sorted_terms)

    term_restore_pat = re.compile(
        r"⟦#\s*(\d{3,4})\s*#⟧"
        r"|(?:_\s*){1,2}TERM\s*_\s*(\d+)(?:\s*_){1,2}"
        r"|__\s*TERM\s*_\s*(\d+)\s*__"
        r"|\[\s*TERM\s*_\s*(\d+)\s*\]"
        r"|__TERM_(\d+)__"
        r"|\[\s*T\s*(\d+)\s*\]"
    )

    def restore_terms(text: str, t_map: Dict[int, Tuple[str, str]]) -> Tuple[str, bool]:
        if not t_map:
            return text, True
        restored_indices = set()
        def _sub(m):
            if m.group(1) is not None:
                num_val = int(m.group(1))
                idx = num_val - 800 if num_val >= 800 else -1
                if idx in t_map:
                    restored_indices.add(idx)
                    return t_map[idx][1]
                return m.group(0)
            idx_str = m.group(2) or m.group(3) or m.group(4) or m.group(5) or m.group(6)
            if idx_str is not None:
                idx = int(idx_str)
                if idx in t_map:
                    restored_indices.add(idx)
                    return t_map[idx][1]
            return m.group(0)
        out_text = term_restore_pat.sub(_sub, text)
        all_restored = (len(restored_indices) == len(t_map))
        return out_text, all_restored

    expected_tgt_script = get_expected_script(norm_tgt)
    expected_tgt_range = EXPECTED_SCRIPT_RANGES.get(expected_tgt_script) if expected_tgt_script else None

    def _is_wrong_latin_output(candidate_text: str) -> bool:
        """Never flags English target output; checks Latin dominance ONLY for non-Latin targets."""
        if is_english_target or expected_tgt_script == "Latin":
            return False
        latin_count = len(re.findall(r"[A-Za-z]", candidate_text))
        if latin_count <= 5:
            return False
        if expected_tgt_range:
            lo, hi = expected_tgt_range
            tgt_script_count = sum(1 for ch in candidate_text if lo <= ord(ch) <= hi)
            return latin_count > tgt_script_count
        return False

    translated_units: List[Dict[str, Any]] = []
    unit_indices_to_translate: List[int] = []

    for idx, u in enumerate(units):
        u_copy = dict(u)
        is_trans = u_copy.get("is_translatable", True)
        txt = u_copy.get("english_text", "").strip()
        u_type = u_copy.get("block_type")
        # Translate textual running headers (e.g. "VI INDIA'S STRATEGIC INTERESTS..."),
        # while still skipping pure page numbers or bare Roman numerals.
        _is_textual_header = (
            u_type == "header"
            and bool(re.search(r"[A-Za-z]{3,}", txt))
            and not bool(re.fullmatch(r"[\sIVXLCDMivxlcdm0-9\-–—.]+", txt))
        )
        if (not is_trans and not _is_textual_header) or not txt or u_type in ("page_number", "footer") or (u_type == "header" and not _is_textual_header):
            passthrough = u_copy.get("english_text", "")
            u_copy["translated_text"] = passthrough
            u_copy["hindi_text"] = passthrough
            translated_units.append(u_copy)
        else:
            translated_units.append(u_copy)
            unit_indices_to_translate.append(idx)

    # Pack translatable units by token length (cuts NMT padding waste ~45% while restoring exact original order)
    from translation.batch_optimizer import pack_length_sorted_batches

    if len(unit_indices_to_translate) > batch_size:
        seg_items = [(str(idx), translated_units[idx]["english_text"]) for idx in unit_indices_to_translate]
        packed_groups, _, _ = pack_length_sorted_batches(seg_items, max_batch_size=max(1, batch_size))
        batch_index_groups = [
            [int(orig_idx_str) for orig_idx_str, _, _ in grp]
            for grp in packed_groups
        ]
    else:
        batch_index_groups = [
            unit_indices_to_translate[i : i + batch_size]
            for i in range(0, len(unit_indices_to_translate), max(1, batch_size))
        ]

    # Scholarly Latin endnote/footnote citation passthrough (prevents NMT/LLM hallucinating
    # '[नोट]: "37. गलत।"' or '"43. अस्पष्ट।"' on ultra-short '37. Ibid.' / '43. Op. cit.' lines)
    _SCHOLARLY_CITE_RE = re.compile(
        r"^\s*(\d{1,4})\.\s*(Ibid\.?|Op\.?\s*cit\.?|Loc\.?\s*cit\.?)(.*)$",
        re.IGNORECASE,
    )

    def _translate_scholarly_citation_deterministic(src_line: str) -> Optional[str]:
        m = _SCHOLARLY_CITE_RE.match(src_line or "")
        if not m:
            return None
        num, marker, tail = m.group(1), m.group(2).strip().lower(), (m.group(3) or "").strip()
        if is_hindi_target:
            hi_marker = "वही" if marker.startswith("ibid") else "पूर्वोक्त"
            if tail:
                hi_tail = re.sub(r"\bpp?\.\s*", "पृ. ", tail, flags=re.IGNORECASE)
                return f"{num}. {hi_marker}, {hi_tail}"
            return f"{num}. {hi_marker}।"
        return src_line

    for batch_slice_indices in batch_index_groups:
        slice_units = [translated_units[idx] for idx in batch_slice_indices]

        # 1. Detach fused footnote refs (e.g. 'diversity.1' -> 'diversity. 1'),
        #    mask URLs/emails/ISBNs/numbers (token_masker), and mask domain terms & acronyms
        from translation.token_masker import (
            detach_fused_footnote_refs,
            mask_non_translatable_tokens,
            repair_spaced_urls,
            unmask_non_translatable_tokens,
        )

        masked_batch = []
        maps_batch = []
        nt_maps_batch = []
        cite_overrides: Dict[int, str] = {}
        for s_i, u in enumerate(slice_units):
            cite_hit = _translate_scholarly_citation_deterministic(u["english_text"])
            if cite_hit is not None:
                cite_overrides[s_i] = cite_hit
                masked_batch.append(u["english_text"])
                maps_batch.append({})
                nt_maps_batch.append({})
                continue
            if norm_src in ("eng", "en") and norm_tgt not in ("eng", "en"):
                _u_src = u["english_text"]
                _all_alpha = sum(1 for ch in _u_src if ch.isalpha())
                _lat_alpha = sum(1 for ch in _u_src if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
                if (
                    _all_alpha > 0
                    and (_lat_alpha / float(_all_alpha)) < 0.10
                    and verify_target_script("source_check", _u_src, "eng", norm_tgt, min_ratio=0.70)["ok"]
                ):
                    cite_overrides[s_i] = _u_src
                    masked_batch.append(_u_src)
                    maps_batch.append({})
                    nt_maps_batch.append({})
                    continue
            from translation.token_masker import (
                rejoin_inline_bullet_list,
                repair_glued_joins,
                split_inline_bullet_list,
            )
            _b_split = split_inline_bullet_list(u["english_text"])
            if _b_split is not None:
                _b_lead, _b_items, _b_seps = _b_split
                _b_masked = [mask_non_translatable_tokens(repair_glued_joins(it)) for it in _b_items]
                _b_srcs = [p[0] for p in _b_masked]
                if hasattr(translator, "translate_batch"):
                    _b_raws = [o.translated_text for o in translator.translate_batch(_b_srcs, source=norm_src, target=norm_tgt, max_length=256)]
                else:
                    _b_raws = [translator.translate(x, norm_src, norm_tgt).translated_text for x in _b_srcs]
                _b_restored = [
                    unmask_non_translatable_tokens(r_it, p[1]) if p[1] else r_it
                    for r_it, p in zip(_b_raws, _b_masked)
                ]
                cite_overrides[s_i] = rejoin_inline_bullet_list(_b_lead, _b_restored, _b_items, _b_seps)
                masked_batch.append(u["english_text"])
                maps_batch.append({})
                nt_maps_batch.append({})
                continue
            detached_src = repair_glued_joins(detach_fused_footnote_refs(u["english_text"]))
            _u_acr_skip = {k.upper() for k in glossary if k.strip().isupper()}
            nt_masked, nt_map = mask_non_translatable_tokens(detached_src, skip_acronyms=_u_acr_skip)
            m_txt, t_map = mask_terms_for_unit(nt_masked)
            masked_batch.append(m_txt)
            maps_batch.append(t_map)
            nt_maps_batch.append(nt_map)

        # 2. Batch translate (reusing multi-page window cache hits first; skipping scholarly citations)
        non_cite_indices = [s_i for s_i in range(len(slice_units)) if s_i not in cite_overrides]
        raw_translations = [""] * len(slice_units)
        for s_i, c_txt in cite_overrides.items():
            raw_translations[s_i] = c_txt
        uncached_indices: List[int] = []
        for s_i in non_cite_indices:
            if masked_translation_cache is not None and masked_batch[s_i] in masked_translation_cache:
                raw_translations[s_i] = masked_translation_cache[masked_batch[s_i]]
            else:
                uncached_indices.append(s_i)
        if uncached_indices:
            sub_masked = [masked_batch[s_i] for s_i in uncached_indices]
            try:
                from services.gpu_stage_profiler import record_profiler_counter
                record_profiler_counter("stage2_primary_gpu_calls", 1)
                record_profiler_counter("stage2_primary_units", len(sub_masked))
                if hasattr(translator, "translate_batch"):
                    batch_outputs = translator.translate_batch(sub_masked, source=norm_src, target=norm_tgt, max_length=512)
                    sub_raw = [out.translated_text for out in batch_outputs]
                else:
                    sub_raw = [
                        translator.translate(m_txt, norm_src, norm_tgt).translated_text
                        for m_txt in sub_masked
                    ]
                for idx_pos, s_i in enumerate(uncached_indices):
                    tr_s = sub_raw[idx_pos] if idx_pos < len(sub_raw) else ""
                    raw_translations[s_i] = tr_s
                    if masked_translation_cache is not None:
                        masked_translation_cache[masked_batch[s_i]] = tr_s
            except (JobCancelledByUser, TenantIsolationError, TranslationJobError):
                raise
            except Exception as e:
                log_human_review_flag(page_number, "Batch Translation Failed", str(e))
                raise TranslationJobError(
                    f"Translation failed on page {page_number} ({norm_src} -> {norm_tgt}) "
                    f"using {translator.get_name()}: {e}",
                    "Verify the selected translation model weights are installed or switch to another ready model in the sidebar.",
                ) from e

        # 3. Restore and verify placeholders (domain terms + non-translatable tokens + URL repair)
        from services.gpu_stage_profiler import active_profiler_stage, record_profiler_counter
        restored_list: List[str] = []
        lost_ph_indices: List[int] = []
        for j, u in enumerate(slice_units):
            raw_t = raw_translations[j] if j < len(raw_translations) else ""
            t_map = maps_batch[j]
            nt_map = nt_maps_batch[j]
            restored_t, all_found = restore_terms(raw_t, t_map)
            if nt_map:
                restored_t = unmask_non_translatable_tokens(restored_t, nt_map)
            restored_t = repair_spaced_urls(restored_t)
            restored_list.append(restored_t)
            if not all_found:
                lost_ph_indices.append(j)

        # Phase 3 Batched Placeholder Retry: translate all units that lost a domain-term placeholder in ONE batch call
        if lost_ph_indices:
            try:
                ph_retry_inputs = [slice_units[j]["english_text"] for j in lost_ph_indices]
                with active_profiler_stage("retries"):
                    record_profiler_counter("retry_gpu_calls", 1)
                    if hasattr(translator, "translate_batch"):
                        ph_retry_outs = [
                            o.translated_text
                            for o in translator.translate_batch(
                                ph_retry_inputs, source=norm_src, target=norm_tgt, max_length=512
                            )
                        ]
                    else:
                        ph_retry_outs = [
                            translator.translate(txt_in, source=norm_src, target=norm_tgt).translated_text
                            for txt_in in ph_retry_inputs
                        ]
                for j, r_txt in zip(lost_ph_indices, ph_retry_outs):
                    t_map = maps_batch[j]
                    restored_list[j] = gm.apply_fallback_replacement(
                        r_txt,
                        norm_src,
                        norm_tgt,
                        [v[0] for v in t_map.values()],
                        domain_profile=profile,
                    )
            except (JobCancelledByUser, TenantIsolationError):
                raise
            except Exception as _ph_retry_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident(
                    "translation.translation_pipeline",
                    "placeholder_retry",
                    _ph_retry_exc,
                    context=f"page={page_number}",
                    severity="warning",
                )

        # 4 & 5. Language-gated deterministic rules, consistency memory & post-editor in exact unit order
        fluency_list: List[Dict[str, Any]] = []
        comp_retry_flat_inputs: List[str] = []
        comp_retry_meta: List[Tuple[int, int, int, List[Tuple[str, Dict[str, str]]], bool, bool, str, int, int]] = []

        for j, u in enumerate(slice_units):
            restored_t = restored_list[j]
            nt_map = nt_maps_batch[j]
            if is_hindi_target and verify_target_script(u["english_text"], restored_t, norm_src, norm_tgt)["ok"]:
                restored_t = apply_pre_editor_hindi_rules(
                    u["english_text"],
                    restored_t,
                    page_number=page_number,
                    target_lang=norm_tgt,
                    domain_profile=profile,
                )
            restored_t = cm.enforce_consistency(u["english_text"], restored_t, page_number=page_number)

            if is_hindi_target and post_editor and getattr(post_editor, "enabled", False):
                restored_t, was_ed, _ = post_editor.post_edit_block(
                    u["english_text"], restored_t, block_type=u.get("block_type", "paragraph"), page_number=page_number
                )
                restored_t = cm.enforce_consistency(u["english_text"], restored_t, page_number=page_number)

            if is_hindi_target:
                restored_t = normalize_visarga_colon(u["english_text"], restored_t, target_lang=norm_tgt)
            elif is_english_target:
                restored_t = postprocess_english_translation(restored_t, return_records=False)
            restored_list[j] = restored_t

            # 6. Language-aware quality & fluency check — collect any retries into ONE batched GPU call
            _check_t = restored_t
            if nt_map:
                for _nt_orig in nt_map.values():
                    _check_t = _check_t.replace(_nt_orig, " ")
            _en_src_clean = (u["english_text"] or "").strip()
            _en_wc = len(re.findall(r"[A-Za-z0-9]+", _en_src_clean))
            _hi_wc = len(re.findall(r"[\u0900-\u097F]+|[A-Za-z0-9]+", (restored_t or "").strip()))
            is_empty = not restored_t.strip()
            has_trunc_ellipsis = bool(
                re.search(r"(?:\.\.\.|…)\s*$", (restored_t or "").strip())
                and not re.search(r"(?:\.\.|…)\s*$", _en_src_clean)
            )
            is_too_short = (
                (_hi_wc < int(_en_wc * 0.60))
                if (_en_wc >= 8 and is_hindi_target)
                else ((len(restored_t.strip()) < len(_en_src_clean) * 0.3) if len(_en_src_clean) > 15 else False)
            )
            is_mostly_latin = _is_wrong_latin_output(_check_t)
            fluency_chk = score_translation_fluency(u["english_text"], _check_t, norm_src, norm_tgt)
            fluency_list.append(fluency_chk)
            fluency_retry = bool(fluency_chk.get("needs_retry"))
            completeness_failed = is_empty or is_too_short or has_trunc_ellipsis

            if j not in cite_overrides and (completeness_failed or is_mostly_latin or fluency_retry):
                log_human_review_flag(
                    page_number,
                    f"Unit Quality Flag ({u.get('unit_id')} empty={is_empty}, short={is_too_short}, "
                    f"ellipsis={has_trunc_ellipsis}, latin={is_mostly_latin}, fluency={fluency_chk.get('score')})",
                    f"{u['english_text'][:80]} -> {restored_t[:80]}",
                )
                from translation.indictrans2_translator import IndicTrans2Translator
                retry_sents = (
                    IndicTrans2Translator.split_long_paragraph_at_sentences(_en_src_clean, max_chars=240)
                    if completeness_failed
                    else [_en_src_clean]
                )
                sent_masked_pairs = [mask_non_translatable_tokens(detach_fused_footnote_refs(s)) for s in retry_sents]
                st_k = len(comp_retry_flat_inputs)
                comp_retry_flat_inputs.extend(p[0] for p in sent_masked_pairs)
                comp_retry_meta.append((
                    j,
                    st_k,
                    len(comp_retry_flat_inputs),
                    sent_masked_pairs,
                    completeness_failed,
                    is_mostly_latin,
                    _en_src_clean,
                    _en_wc,
                    _hi_wc,
                ))

        # Execute ALL completeness/Latin/fluency retries for this slice in ONE batched GPU call
        if comp_retry_flat_inputs:
            prev_beams = getattr(translator, "_num_beams", None)
            bumped_beams = False
            try:
                if hasattr(translator, "configure_decoding") and isinstance(prev_beams, int) and prev_beams < 4:
                    translator.configure_decoding(num_beams=4)
                    bumped_beams = True
                with active_profiler_stage("retries"):
                    record_profiler_counter("retry_gpu_calls", 1)
                    record_profiler_counter("stage2_completeness_retry_units", len(comp_retry_meta))
                    if hasattr(translator, "translate_batch"):
                        batched_retry_outs = [
                            o.translated_text
                            for o in translator.translate_batch(
                                comp_retry_flat_inputs, source=norm_src, target=norm_tgt, max_length=512
                            )
                        ]
                    else:
                        batched_retry_outs = [
                            translator.translate(si, source=norm_src, target=norm_tgt).translated_text
                            for si in comp_retry_flat_inputs
                        ]
                for (
                    j,
                    st_k,
                    en_k,
                    sent_masked_pairs,
                    completeness_failed,
                    is_mostly_latin,
                    _en_src_clean,
                    _en_wc,
                    _hi_wc,
                ) in comp_retry_meta:
                    u = slice_units[j]
                    sent_outs = batched_retry_outs[st_k:en_k]
                    restored_parts = [
                        repair_spaced_urls(unmask_non_translatable_tokens(so, mp[1]))
                        for so, mp in zip(sent_outs, sent_masked_pairs)
                        if (so or "").strip()
                    ]
                    retry_text = " ".join(restored_parts).strip()
                    if retry_text:
                        cand_fluency = score_translation_fluency(u["english_text"], retry_text, norm_src, norm_tgt)
                        cand_hi_wc = len(re.findall(r"[\u0900-\u097F]+|[A-Za-z0-9]+", retry_text))
                        if (
                            completeness_failed
                            or is_mostly_latin
                            or cand_hi_wc > _hi_wc
                            or cand_fluency["score"] >= fluency_list[j]["score"]
                        ):
                            restored_t = retry_text
                            fluency_list[j] = cand_fluency
                            if is_hindi_target and verify_target_script(u["english_text"], restored_t, norm_src, norm_tgt)["ok"]:
                                restored_t = apply_pre_editor_hindi_rules(
                                    u["english_text"],
                                    restored_t,
                                    page_number=page_number,
                                    target_lang=norm_tgt,
                                    domain_profile=profile,
                                )
                            restored_t = cm.enforce_consistency(u["english_text"], restored_t, page_number=page_number)
                            if is_english_target:
                                restored_t = postprocess_english_translation(restored_t, return_records=False)
                            restored_list[j] = restored_t
            except (JobCancelledByUser, TenantIsolationError):
                raise
            except Exception as _retry_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident(
                    "translation.translation_pipeline",
                    "completeness_retry",
                    _retry_exc,
                    context=f"page={page_number}",
                    severity="warning",
                )
            finally:
                if bumped_beams and hasattr(translator, "configure_decoding") and prev_beams is not None:
                    translator.configure_decoding(num_beams=prev_beams)

            for (
                j,
                _st_k,
                _en_k,
                _smp,
                _cf,
                _iml,
                _en_src_clean,
                _en_wc,
                _hi_wc,
            ) in comp_retry_meta:
                u = slice_units[j]
                restored_t = restored_list[j]
                _post_wc = len(re.findall(r"[\u0900-\u097F]+|[A-Za-z0-9]+", (restored_t or "").strip()))
                _still_ellipsis = bool(
                    re.search(r"(?:\.\.\.|…)\s*$", (restored_t or "").strip())
                    and not re.search(r"(?:\.\.|…)\s*$", _en_src_clean)
                )
                if (
                    not (restored_t or "").strip()
                    or _still_ellipsis
                    or (_en_wc >= 8 and is_hindi_target and _post_wc < int(_en_wc * 0.60))
                ):
                    u["needs_human_review"] = True
                    u["completeness_failed"] = True
                    log_human_review_flag(
                        page_number,
                        f"COMPLETENESS_GATE_FAILED ({u.get('unit_id')}: {_post_wc}/{_en_wc} words, ellipsis={_still_ellipsis})",
                        f"{_en_src_clean[:100]} -> {(restored_t or '')[:100]}",
                    )

        for j, u in enumerate(slice_units):
            fluency_chk = fluency_list[j]
            restored_t = restored_list[j]
            if norm_tgt != norm_src:
                def _pass1_retry_zero(_s_src: str, _s_dirty: str, _t0: float) -> str:
                    try:
                        m_txt, m_map = mask_non_translatable_tokens(detach_fused_footnote_refs(_s_src))
                        r_out = translator.translate(m_txt, source=norm_src, target=norm_tgt).translated_text
                        return repair_spaced_urls(unmask_non_translatable_tokens(r_out, m_map))
                    except JobCancelledByUser:
                        raise
                    except Exception:
                        return ""

                p1_pure = enforce_segment_script_purity(
                    source_text=str(u.get("english_text") or ""),
                    translated_text=restored_t,
                    target_lang=norm_tgt,
                    retry_fn=_pass1_retry_zero,
                )
                restored_t = str(p1_pure["text"] or restored_t)
                if p1_pure.get("needs_manual_review"):
                    u["needs_manual_review"] = True
                    u["needs_human_review"] = True
                    u["manual_review_reason"] = str(p1_pure.get("reason") or "")
                if glossary and not u.get("is_human_locked"):
                    from translation.unified_glossary import resolve_unified_glossary
                    _ug_u = resolve_unified_glossary(
                        source_lang=norm_src,
                        target_lang=norm_tgt,
                        domain_profile=profile,
                        glossary_manager=gm,
                        entity_locks=getattr(cm, "_entity_locks", None) or None,
                        extra_glossary=getattr(gm, "extra_glossary", None) or None,
                    )
                    restored_t, _ = _ug_u.enforce_deterministic(
                        str(u.get("english_text") or ""),
                        restored_t,
                        is_human_locked=bool(u.get("is_human_locked")),
                    )
            u["fluency_score"] = int(fluency_chk.get("score", 100))
            u["fluency_issues"] = list(fluency_chk.get("issues", []))
            u["translated_text"] = restored_t
            u["hindi_text"] = restored_t

    return translated_units



def _translated_blocks(units: List[Dict[str, Any]], page_number: int) -> List[Dict[str, Any]]:
    """The translated units of a page in the block form that the other exporters read."""
    blocks = []
    for u in units:
        text = (u.get("translated_text") or u.get("hindi_text") or u.get("english_text", "")).strip()
        if not text or u.get("block_type") == CONTINUATION:
            continue
        blocks.append({
            "block_id": u.get("unit_id"),
            "block_type": u.get("block_type"),
            "text": u.get("english_text"),
            "translated_text": text,
            "bbox": u.get("bbox"),
            "font_size": u.get("font_size"),
            "is_bold": u.get("is_bold"),
            "page_number": page_number,
            "label": u.get("label", ""),
            "section_number": u.get("section_number", ""),
            "bullet_char": u.get("bullet_char", ""),
        })
    return blocks


def _finish_shared_paragraphs(
    pages: List[Dict[str, Any]],
    translate: Callable[[str], str],
    source_lang: str,
    target_lang: str,
    domain_profile: str,
) -> None:
    """Gives each page its own part of a paragraph that runs over a page break, and checks those pages."""
    changed, unfilled = give_back_joined_text(pages, translate)
    for page in pages:
        number = page.get("page_number")
        if number not in changed:
            continue
        source = source_without_headers(str(page.get("original_text") or ""), page["units"])
        text = page["translated_text"]
        page["translated_blocks"] = _translated_blocks(page["units"], number)
        page["sanity_report"] = evaluate_translation_sanity(source, text, source_lang, target_lang)
        page["quality_report"] = check_translation_quality(
            source,
            text,
            source_lang=source_lang,
            target_lang=target_lang,
            page_number=number,
            domain_profile=domain_profile,
            auto_log_flags=True,
        )
        if number in unfilled:
            page["needs_manual_review"] = True
            page["manual_review_reason"] = "page_not_translated"


def translate_page(
    page_data: Dict[str, Any],
    source_lang: str,
    target_lang: str,
    translator: Translator,
    secondary_translator: Optional[Translator] = None,
    compare_mode: bool = False,
    agreement_threshold: float = 0.60,
    glossary_manager: Optional[GlossaryManager] = None,
    consistency_memory: Optional[ConsistencyMemory] = None,
    post_editor: Optional[Any] = None,
    blocks: Optional[List[Any]] = None,
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    masked_translation_cache: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Translates a single page's text with Unicode Indic pre-processing, line/word healing,
    sentence segmentation, glossary preservation with fallback, strict language-specific
    rule gating, and domain-profile isolation.
    If compare_mode is True and secondary_translator is provided, runs the secondary
    engine sequentially and computes lexical agreement between engines.
    """
    norm_src = normalize_language_code(source_lang) or source_lang.lower().strip()
    norm_tgt = normalize_language_code(target_lang) or target_lang.lower().strip()
    profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)
    is_hindi_target = (norm_tgt == "hin")
    is_english_target = (norm_tgt == "eng")

    p_num = page_data.get("page_number", page_data.get("page_num", 1))
    orig_text = page_data.get("text", "")

    if not orig_text.strip():
        return {
            "page_number": p_num,
            "original_text": "",
            "raw_extracted_text": "",
            "cleaned_text": "",
            "modified_words": [],
            "translated_text": "",
            "source_language": norm_src,
            "target_language": norm_tgt,
            "engine": translator.get_name(),
            "was_pivoted": False,
            "pivot_notice": "",
            "word_count": 0,
            "char_count": 0,
            "sanity_report": evaluate_translation_sanity("", "", norm_src, norm_tgt),
            "quality_report": HindiQualityReport(is_valid=True, page_number=p_num),
            "skipped": False,
            "comparison": None,
        }

    # 1. Clean and join lines, filter real page numbers, clean doubled trailing characters
    cleaned_text, modified_words = clean_and_join_lines(orig_text)
    if not cleaned_text.strip():
        cleaned_text = orig_text.strip()

    # Same language skip
    if norm_src == norm_tgt:
        return {
            "page_number": p_num,
            "original_text": cleaned_text,
            "raw_extracted_text": orig_text,
            "cleaned_text": cleaned_text,
            "modified_words": modified_words,
            "translated_text": cleaned_text,
            "source_language": norm_src,
            "target_language": norm_tgt,
            "engine": translator.get_name(),
            "was_pivoted": False,
            "pivot_notice": f"Source and target languages are both '{norm_src}'. Translation skipped.",
            "word_count": len(cleaned_text.split()),
            "char_count": len(cleaned_text),
            "sanity_report": evaluate_translation_sanity(cleaned_text, cleaned_text, norm_src, norm_tgt),
            "quality_report": HindiQualityReport(is_valid=True, page_number=p_num),
            "skipped": True,
            "comparison": None,
        }

    gm = glossary_manager or GlossaryManager(domain_profile=profile)
    cm = consistency_memory or ConsistencyMemory(
        glossary_manager=gm,
        source_lang=norm_src,
        target_lang=norm_tgt,
        domain_profile=profile,
    )

    def _translate_sentence_with_glossary(
        sent: str,
        engine: Translator,
        context: Optional[str] = None
    ) -> Tuple[str, bool, str]:
        masked_sent, tag_map, matched_terms = gm.mask_terms(
            sent, norm_src, norm_tgt, domain_profile=profile
        )
        was_piv = False
        piv_notice = ""
        trans_kwargs: Dict[str, Any] = {}
        if context and getattr(engine, "supports_context", False):
            trans_kwargs["context"] = context

        try:
            if tag_map:
                out: TranslationOutput = engine.translate(masked_sent, norm_src, norm_tgt, **trans_kwargs)
                if not out.translated_text and sent.strip():
                    raise TranslationError(f"IndicTrans2 returned empty output on page {p_num}")
                if out.was_pivoted:
                    was_piv = True
                    piv_notice = out.notice
                restored, all_found = gm.restore_terms(out.translated_text, tag_map)
                # Condition 1: If any tag is missing or altered, re-translate without tags and apply safe text replacement
                if not all_found:
                    raw_out: TranslationOutput = engine.translate(sent, norm_src, norm_tgt, **trans_kwargs)
                    if not raw_out.translated_text and sent.strip():
                        raise TranslationError(f"IndicTrans2 returned empty output on page {p_num}")
                    if raw_out.was_pivoted:
                        was_piv = True
                        piv_notice = raw_out.notice
                    restored = gm.apply_fallback_replacement(
                        raw_out.translated_text,
                        norm_src,
                        norm_tgt,
                        matched_terms,
                        domain_profile=profile,
                    )
                    # Language-gated quality check on fallback path
                    if is_hindi_target:
                        fb_report = check_hindi_quality(
                            sent,
                            restored,
                            page_number=p_num,
                            auto_log_flags=True,
                            target_lang=norm_tgt,
                            domain_profile=profile,
                        )
                        if not fb_report.is_valid:
                            for iss in fb_report.issues:
                                log_human_review_flag(
                                    p_num,
                                    f"Fallback Restore Quality Flag: {iss.description}",
                                    iss.snippet
                                )
                return restored, was_piv, piv_notice
            else:
                out: TranslationOutput = engine.translate(sent, norm_src, norm_tgt, **trans_kwargs)
                if not out.translated_text and sent.strip():
                    raise TranslationError(f"IndicTrans2 returned empty output on page {p_num}")
                return out.translated_text, out.was_pivoted, out.notice
        except (JobCancelledByUser, TenantIsolationError):
            raise
        except Exception as e:
            err_msg = f"IndicTrans2 translation failure on page {p_num}: {e}"
            log_human_review_flag(p_num, "IndicTrans2 Failure", f"{sent[:120]} -> {e}")
            raise TranslationError(err_msg) from e

    # =========================================================================
    # PHASE B: CLEAN TRANSLATION UNITS PATH (Prompt 10)
    # =========================================================================
    page_units = page_data.get("units")
    if page_units:
        sidebox_label_map = {
            "important": "महत्वपूर्ण",
            "tips": "सुझाव",
            "hint": "संकेत",
            "note": "नोट",
            "do you know?": "क्या आप जानते हैं?",
            "did you know?": "क्या आप जानते हैं?",
            "caution": "सावधानी",
            "warning": "चेतावनी"
        }
        translated_units = translate_units_batch(
            units=page_units,
            page_number=p_num,
            translator=translator,
            glossary_manager=gm,
            consistency_memory=cm,
            post_editor=post_editor if is_hindi_target else None,
            source_lang=norm_src,
            target_lang=norm_tgt,
            batch_size=resolve_pipeline_batch_size(translator),
            domain_profile=profile,
            masked_translation_cache=masked_translation_cache,
        )
        final_translated_text = page_text_from_units(translated_units)
        return {
            "page_number": p_num,
            "original_text": orig_text,
            "raw_extracted_text": orig_text,
            "cleaned_text": orig_text,
            "modified_words": [],
            "translated_text": final_translated_text,
            "translated_blocks": _translated_blocks(translated_units, p_num),
            "units": translated_units,
            "source_language": norm_src,
            "target_language": norm_tgt,
            "engine": translator.get_name(),
            "was_pivoted": False,
            "pivot_notice": "",
            "word_count": len(final_translated_text.split()),
            "char_count": len(final_translated_text),
            "sanity_report": evaluate_translation_sanity(orig_text, final_translated_text, norm_src, norm_tgt),
            "quality_report": check_translation_quality(
                source_without_headers(orig_text, translated_units),
                final_translated_text,
                source_lang=norm_src,
                target_lang=norm_tgt,
                page_number=p_num,
                domain_profile=profile,
                # A page that shares a paragraph with another page is checked once it has its own part.
                auto_log_flags=not shares_a_paragraph(translated_units),
            ),
            "skipped": False,
            "comparison": None,
        }

    # =========================================================================
    # BLOCK-AWARE TRANSLATION PATH (Step 2: Paragraph-aware blocks)
    # =========================================================================
    page_blocks = blocks or page_data.get("blocks")
    if page_blocks:
        translated_blocks = []
        was_pivoted = False
        pivot_notice = ""

        sidebox_label_map = {
            "important": "महत्वपूर्ण",
            "tips": "सुझाव",
            "hint": "संकेत",
            "note": "नोट",
            "do you know?": "क्या आप जानते हैं?",
            "did you know?": "क्या आप जानते हैं?",
            "caution": "सावधानी",
            "warning": "चेतावनी"
        }

        def _polish_block_text(src_txt: str, out_txt: str, block_type: str) -> str:
            if is_hindi_target and verify_target_script(src_txt, out_txt, norm_src, norm_tgt)["ok"]:
                out_txt = apply_pre_editor_hindi_rules(
                    src_txt, out_txt, page_number=p_num, target_lang=norm_tgt, domain_profile=profile
                )
            out_txt = cm.enforce_consistency(src_txt, out_txt, page_number=p_num)
            if is_hindi_target and post_editor and getattr(post_editor, "enabled", False):
                out_txt, _, _ = post_editor.post_edit_block(src_txt, out_txt, block_type=block_type, page_number=p_num)
                out_txt = cm.enforce_consistency(src_txt, out_txt, page_number=p_num)
            if is_hindi_target:
                out_txt = normalize_visarga_colon(src_txt, out_txt, target_lang=norm_tgt)
            elif is_english_target:
                out_txt = postprocess_english_translation(out_txt, return_records=False)
            return out_txt

        prev_block_text = ""
        for blk in page_blocks:
            b_dict = blk.to_dict() if hasattr(blk, "to_dict") else dict(blk)
            b_type = b_dict.get("block_type", "paragraph")
            b_text = b_dict.get("text", "")
            is_trans = b_dict.get("is_translatable", True)

            if not is_trans or not b_text.strip():
                translated_blocks.append({**b_dict, "translated_text": b_text})
                continue

            ctx = prev_block_text if prev_block_text else None

            if b_type == "paragraph":
                p_sentences = split_into_sentences(b_text) or [b_text]
                if len(p_sentences) <= 2 and len(b_text) <= 250:
                    p_groups = [b_text]
                else:
                    p_groups = []
                    curr_grp = []
                    curr_len = 0
                    for s in p_sentences:
                        if curr_grp and (len(curr_grp) >= 2 or (curr_len + len(s) + 1 > 250)):
                            p_groups.append(" ".join(curr_grp))
                            curr_grp = [s]
                            curr_len = len(s)
                        else:
                            curr_grp.append(s)
                            curr_len += len(s) + (1 if curr_grp else 0)
                    if curr_grp:
                        p_groups.append(" ".join(curr_grp))

                p_trans_parts = []
                for grp in p_groups:
                    t_grp, p_piv, p_not = _translate_sentence_with_glossary(grp, translator, context=ctx)
                    p_trans_parts.append(t_grp)
                    if p_piv:
                        was_pivoted = True
                        pivot_notice = p_not
                trans_p = _polish_block_text(b_text, " ".join(p_trans_parts), "paragraph")
                translated_blocks.append({**b_dict, "translated_text": trans_p})

            elif b_type in ("bullet_item", "sub_item"):
                b_sentences = split_into_sentences(b_text) or [b_text]
                if len(b_sentences) <= 2 and len(b_text) <= 250:
                    b_groups = [b_text]
                else:
                    b_groups = []
                    curr_grp = []
                    curr_len = 0
                    for s in b_sentences:
                        if curr_grp and (len(curr_grp) >= 2 or (curr_len + len(s) + 1 > 250)):
                            b_groups.append(" ".join(curr_grp))
                            curr_grp = [s]
                            curr_len = len(s)
                        else:
                            curr_grp.append(s)
                            curr_len += len(s) + (1 if curr_grp else 0)
                    if curr_grp:
                        b_groups.append(" ".join(curr_grp))

                b_trans_parts = []
                for grp in b_groups:
                    t_grp, p_piv, p_not = _translate_sentence_with_glossary(grp, translator, context=ctx)
                    b_trans_parts.append(t_grp)
                    if p_piv:
                        was_pivoted = True
                        pivot_notice = p_not
                t_b = re.sub(r"^[•\-–*]\s*", "", " ".join(b_trans_parts)).strip()
                t_b = _polish_block_text(b_text, t_b, b_type)
                translated_blocks.append({**b_dict, "translated_text": t_b})

            elif b_type == "heading":
                sec_num = b_dict.get("section_number", "")
                t_h, p_piv, p_not = _translate_sentence_with_glossary(b_text, translator, context=ctx)
                if p_piv:
                    was_pivoted = True
                    pivot_notice = p_not
                if sec_num and not t_h.startswith(sec_num):
                    t_h = re.sub(r"^(\d+\.\s*\d+(?:\.\s*\d+)*)\s*", f"{sec_num} ", t_h)
                    if not t_h.startswith(sec_num):
                        t_h = f"{sec_num} {t_h}"
                t_h = _polish_block_text(b_text, t_h, "heading")
                translated_blocks.append({**b_dict, "translated_text": t_h})

            elif b_type == "side_box":
                raw_label = b_dict.get("label", "Note")
                out_label = sidebox_label_map.get(raw_label.lower(), raw_label) if is_hindi_target else raw_label
                t_sb, p_piv, p_not = _translate_sentence_with_glossary(b_text, translator, context=ctx)
                if p_piv:
                    was_pivoted = True
                    pivot_notice = p_not
                t_sb = _polish_block_text(b_text, t_sb, "side_box")
                translated_blocks.append({
                    **b_dict,
                    "translated_text": t_sb,
                    "translated_label": out_label
                })

            elif b_type in ("mcq_question", "mcq_option", "toc_line", "sub_item"):
                t_item, p_piv, p_not = _translate_sentence_with_glossary(b_text, translator, context=ctx)
                if p_piv:
                    was_pivoted = True
                    pivot_notice = p_not
                t_item = _polish_block_text(b_text, t_item, b_type)
                translated_blocks.append({**b_dict, "translated_text": t_item})

            elif b_type in ("caption", "figure_caption", "figure"):
                t_cap, p_piv, p_not = _translate_sentence_with_glossary(b_text, translator, context=ctx)
                if p_piv:
                    was_pivoted = True
                    pivot_notice = p_not
                t_cap = _polish_block_text(b_text, t_cap, "caption")
                translated_blocks.append({**b_dict, "translated_text": t_cap})

            else:
                t_other, p_piv, p_not = _translate_sentence_with_glossary(b_text, translator, context=ctx)
                if p_piv:
                    was_pivoted = True
                    pivot_notice = p_not
                t_other = _polish_block_text(b_text, t_other, b_type)
                translated_blocks.append({**b_dict, "translated_text": t_other})

            prev_block_text = b_text

        # Assemble full text with structured paragraph breaks
        page_parts = []
        for tb in translated_blocks:
            b_type = tb.get("block_type")
            t_txt = tb.get("translated_text", "")
            if not t_txt.strip():
                continue
            if b_type == "side_box":
                default_lbl = "नोट" if is_hindi_target else "Note"
                lbl = tb.get("translated_label", default_lbl)
                page_parts.append(f"[{lbl}]:\n\"{t_txt}\"")
            elif b_type == "bullet_item":
                b_char = tb.get("bullet_char", "•")
                page_parts.append(f"{b_char} {t_txt}")
            elif b_type == "heading":
                page_parts.append(f"\n{t_txt}\n")
            else:
                page_parts.append(t_txt)

        final_translated_text = "\n\n".join(page_parts)
        final_translated_text = re.sub(r"\n{3,}", "\n\n", final_translated_text).strip()
        final_translated_text = cm.enforce_consistency(orig_text, final_translated_text, page_number=p_num)
        if norm_tgt != norm_src and not page_data.get("is_human_locked"):
            from translation.unified_glossary import resolve_unified_glossary
            _ug_blk = resolve_unified_glossary(
                source_lang=norm_src,
                target_lang=norm_tgt,
                domain_profile=profile,
                glossary_manager=gm,
                entity_locks=getattr(cm, "_entity_locks", None) or None,
                extra_glossary=getattr(gm, "extra_glossary", None) or None,
            )
            if _ug_blk.has_terms:
                final_translated_text, _ = _ug_blk.enforce_deterministic(orig_text, final_translated_text)
        quality_report = check_translation_quality(
            orig_text,
            final_translated_text,
            source_lang=norm_src,
            target_lang=norm_tgt,
            page_number=p_num,
            domain_profile=profile,
            auto_log_flags=True,
        )

        return {
            "page_number": p_num,
            "original_text": orig_text,
            "raw_extracted_text": orig_text,
            "cleaned_text": orig_text,
            "modified_words": [],
            "translated_text": final_translated_text,
            "translated_blocks": translated_blocks,
            "source_language": norm_src,
            "target_language": norm_tgt,
            "engine": translator.get_name(),
            "was_pivoted": was_pivoted,
            "pivot_notice": pivot_notice,
            "word_count": len(final_translated_text.split()),
            "char_count": len(final_translated_text),
            "sanity_report": evaluate_translation_sanity(orig_text, final_translated_text, norm_src, norm_tgt),
            "quality_report": quality_report,
            "skipped": False,
            "comparison": None,
        }

    # =========================================================================
    # FALLBACK WHOLE-PAGE PATH (for backward compatibility when blocks are omitted)
    # =========================================================================
    import logging
    logging.getLogger("translation_pipeline").warning(
        "translate_page: using deprecated whole-page fallback path because 'blocks' was not provided in page_data."
    )
    sentences = split_into_sentences(cleaned_text)
    if not sentences:
        sentences = [cleaned_text]

    translated_sentences = []
    was_pivoted = False
    pivot_notice = ""

    for sent in sentences:
        res_text, p_piv, p_not = _translate_sentence_with_glossary(sent, translator)
        translated_sentences.append(res_text)
        if p_piv:
            was_pivoted = True
            pivot_notice = p_not

    cleaned_paras = [p.strip() for p in cleaned_text.split("\n\n") if p.strip()]
    translated_parts = []
    for i, res_text in enumerate(translated_sentences):
        src_sent = sentences[i] if i < len(sentences) else ""
        if is_section_heading(src_sent):
            res_text = normalize_heading_prefix(src_sent, res_text)

        if i == 0:
            translated_parts.append(res_text)
        elif is_section_heading(src_sent) or (i > 0 and is_section_heading(sentences[i-1])):
            translated_parts.append("\n\n" + res_text)
        else:
            is_para_start = any(p.strip().startswith(src_sent.strip()) for p in cleaned_paras[1:])
            if is_para_start:
                translated_parts.append("\n\n" + res_text)
            else:
                translated_parts.append(" " + res_text)

    full_translated = "".join(translated_parts).strip()
    full_translated = clean_repetitive_phrases(full_translated)
    if is_hindi_target and verify_target_script(cleaned_text, full_translated, norm_src, norm_tgt)["ok"]:
        full_translated = apply_pre_editor_hindi_rules(
            cleaned_text, full_translated, page_number=p_num, target_lang=norm_tgt, domain_profile=profile
        )
    full_translated = cm.enforce_consistency(cleaned_text, full_translated, page_number=p_num)
    if norm_tgt != norm_src and not page_data.get("is_human_locked"):
        from translation.unified_glossary import resolve_unified_glossary
        _ug_fb = resolve_unified_glossary(
            source_lang=norm_src,
            target_lang=norm_tgt,
            domain_profile=profile,
            glossary_manager=gm,
            entity_locks=getattr(cm, "_entity_locks", None) or None,
            extra_glossary=getattr(gm, "extra_glossary", None) or None,
        )
        if _ug_fb.has_terms:
            full_translated, _ = _ug_fb.enforce_deterministic(cleaned_text, full_translated)
    if is_hindi_target:
        full_translated = normalize_visarga_colon(cleaned_text, full_translated, target_lang=norm_tgt)

    changed_pronouns = []
    if is_english_target:
        full_translated, changed_pronouns = postprocess_english_translation(full_translated, return_records=True)

    quality_report = check_translation_quality(
        cleaned_text,
        full_translated,
        source_lang=norm_src,
        target_lang=norm_tgt,
        page_number=p_num,
        domain_profile=profile,
        auto_log_flags=True,
    )
    sanity = evaluate_translation_sanity(cleaned_text, full_translated, norm_src, norm_tgt)

    # Optional Sequential Compare Mode (Never run in parallel to protect 8 GB RAM)
    comparison_info = None
    if compare_mode and secondary_translator is not None:
        try:
            sec_translated_sentences = []
            for sent in sentences:
                sec_res, _, _ = _translate_sentence_with_glossary(sent, secondary_translator)
                sec_translated_sentences.append(sec_res)
            secondary_text = " ".join(sec_translated_sentences).strip()
            agree_res = compute_agreement(full_translated, secondary_text, threshold=agreement_threshold)
            comparison_info = {
                "primary_engine": translator.get_name(),
                "secondary_engine": secondary_translator.get_name(),
                "secondary_text": secondary_text,
                "agreement_score": agree_res.score,
                "score_percent": agree_res.score_percent,
                "is_flagged": agree_res.is_flagged,
                "threshold": agree_res.threshold,
                "word_f1": agree_res.word_f1,
                "chrf_score": agree_res.chrf_score,
                "notice": agree_res.notice,
            }
        except JobCancelledByUser:
            raise
        except Exception as e:
            comparison_info = {
                "primary_engine": translator.get_name(),
                "secondary_engine": secondary_translator.get_name(),
                "secondary_text": "",
                "agreement_score": 0.0,
                "score_percent": 0.0,
                "is_flagged": True,
                "threshold": agreement_threshold,
                "error": str(e),
                "notice": f"Comparison failed: {str(e)}",
            }

    return {
        "page_number": p_num,
        "original_text": cleaned_text,
        "raw_extracted_text": orig_text,
        "cleaned_text": cleaned_text,
        "modified_words": modified_words,
        "translated_text": full_translated,
        "source_language": norm_src,
        "target_language": norm_tgt,
        "engine": translator.get_name(),
        "was_pivoted": was_pivoted,
        "pivot_notice": pivot_notice,
        "word_count": len(full_translated.split()),
        "char_count": len(full_translated),
        "sanity_report": sanity,
        "quality_report": quality_report,
        "skipped": False,
        "comparison": comparison_info,
        "literal_audit": audit_literal_translations(full_translated, norm_tgt),
        "changed_pronouns": changed_pronouns,
    }


def get_translation_recovery_path(
    doc_id: str,
    *,
    target_lang: Optional[str] = None,
    context: Optional[Any] = None,
    storage_manager: Optional[Any] = None,
) -> Path:
    """
    Returns the translation recovery JSON path.
    - When `target_lang` is provided, scopes the recovery filename by normalized target
      language so checkpoints for different target languages never collide.
    - In server mode or with explicit TenantJobContext, isolates strictly inside
      `storage/tenants/<tenant_id>/jobs/<job_id>/checkpoints/`.
    """
    from services.tenant_context import resolve_tenant_context
    from services.storage_manager import get_storage_manager, sanitize_stem

    ctx = resolve_tenant_context(context, require_in_server_mode=True, require_job=True)
    safe = "".join(c for c in doc_id if c.isalnum() or c in ("-", "_")) or "document"
    norm_tgt = normalize_language_code(target_lang) if target_lang else ""
    lang_suffix = f"_{norm_tgt}" if norm_tgt else ""

    if ctx is not None:
        sm = storage_manager or get_storage_manager()
        clean = sanitize_stem(safe)
        return sm.allocate_checkpoint_path(
            f"recovery_trans_{clean}{lang_suffix}_{ctx.job_id}.json",
            context=ctx,
            create=True,
        )
    return RECOVERY_DIR / f".recovery_trans_{safe}{lang_suffix}.json"


def save_translation_recovery(recovery_path: Path, state: Dict[str, Any]):
    try:
        with path_lock(recovery_path):
            atomic_write_json(recovery_path, state, indent=2, default=str)
    except Exception:
        if is_server_mode():
            raise


def load_translation_recovery(
    recovery_path: Path,
    *,
    expected_source_lang: Optional[str] = None,
    expected_target_lang: Optional[str] = None,
    context: Optional[TenantJobContext] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Safely loads completed pages from an interrupted translation recovery checkpoint.
    - Verifies matching source_lang and target_lang when present.
    - In server mode, strictly enforces tenant_id and job_id ownership, failing closed
      on missing, empty, malformed, or mismatched ownership metadata.
    - Preserves legacy desktop-mode recovery compatibility when running in desktop mode.
    - Deduplicates by `page_number` so repeated pages never create duplicate output.
    Returns: dict mapping 1-indexed `page_number -> page_dict`.
    """
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=False,
    )

    if not recovery_path.is_file():
        return {}
    try:
        with path_lock(recovery_path):
            if not recovery_path.is_file():
                return {}
            with open(recovery_path, "r", encoding="utf-8") as f:
                data = json.load(f)
    except Exception:
        return {}

    if not isinstance(data, dict):
        return {}

    if ctx is not None:
        rec_tenant = data.get("tenant_id")
        rec_job = data.get("job_id")
        if is_server_mode():
            if not isinstance(rec_tenant, str) or not rec_tenant or rec_tenant != ctx.tenant_id:
                raise CrossTenantAccessError(
                    "Recovery checkpoint is missing valid tenant ownership or belongs to another tenant."
                )
            if ctx.job_id:
                if not isinstance(rec_job, str) or not rec_job or rec_job != ctx.job_id:
                    raise CrossTenantAccessError(
                        "Recovery checkpoint is missing valid job ownership or belongs to another job."
                    )
            elif rec_job is not None and not isinstance(rec_job, str):
                raise CrossTenantAccessError(
                    "Recovery checkpoint contains malformed job ownership metadata."
                )
        else:
            if rec_tenant is not None and (
                not isinstance(rec_tenant, str) or not rec_tenant or rec_tenant != ctx.tenant_id
            ):
                raise CrossTenantAccessError(
                    "Cross-tenant recovery checkpoint mismatch detected."
                )
            if rec_job is not None and ctx.job_id and (
                not isinstance(rec_job, str) or not rec_job or rec_job != ctx.job_id
            ):
                raise CrossTenantAccessError(
                    "Cross-job recovery checkpoint mismatch detected."
                )

    if expected_target_lang:
        rec_tgt = normalize_language_code(data.get("target_lang"))
        if rec_tgt and rec_tgt != normalize_language_code(expected_target_lang):
            return {}

    if expected_source_lang:
        rec_src = normalize_language_code(data.get("source_lang"))
        if rec_src and rec_src != normalize_language_code(expected_source_lang):
            return {}

    recovered: Dict[int, Dict[str, Any]] = {}
    pages_list = data.get("pages")
    if isinstance(pages_list, list):
        for p in pages_list:
            if not isinstance(p, dict):
                continue
            p_num = p.get("page_number", p.get("page_num"))
            if isinstance(p_num, int) and p_num > 0 and "translated_text" in p:
                # Keep latest valid entry per page_number without duplicating
                recovered[p_num] = p
    return recovered


def remove_translation_recovery(recovery_path: Path):
    try:
        if recovery_path.is_file():
            recovery_path.unlink()
    except Exception as _sup_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("translation.translation_pipeline", "line_1263", _sup_exc, severity="debug")


def run_translation_pipeline_sync(
    pages: List[Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    translator: Optional[Translator] = None,
    secondary_translator: Optional[Translator] = None,
    compare_mode: bool = False,
    agreement_threshold: float = 0.60,
    doc_id: str = "doc",
    progress_callback: Optional[Callable[[Dict[str, Any], int, int, float], None]] = None,
    *,
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    resume_from_recovery: bool = True,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
) -> Dict[str, Any]:
    """
    Runs document translation synchronously (for CLI / tests / server workers).
    Supports sequential Compare Mode, domain profiles, interrupted-job recovery,
    and explicit TenantJobContext propagation in server mode.
    """
    norm_src = normalize_language_code(source_lang) or source_lang.lower().strip()
    norm_tgt = normalize_language_code(target_lang) or target_lang.lower().strip()
    profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)

    ctx = resolve_tenant_context(
        tenant_context,
        require_in_server_mode=True,
        require_job=True,
    )
    if translator is None:
        translator = get_translator("indictrans2")

    def _execute() -> Dict[str, Any]:
        total_pages = len(pages)
        if total_pages == 0:
            return {
                "success": True,
                "page_count": 0,
                "translated_pages": [],
                "full_translated_text": "",
                "was_pivoted": False,
                "skipped": False,
                "compare_mode": compare_mode,
                "flagged_count": 0,
            }

        # Same language check across whole doc
        if norm_src == norm_tgt:
            same_pages = [
                translate_page(p, norm_src, norm_tgt, translator, domain_profile=profile) for p in pages
            ]
            full_text = "\n\n--- Page Break ---\n\n".join(p["translated_text"] for p in same_pages)
            return {
                "success": True,
                "page_count": total_pages,
                "translated_pages": same_pages,
                "full_translated_text": full_text,
                "was_pivoted": False,
                "skipped": True,
                "message": f"Source and target languages are both '{norm_src}'. Translation skipped.",
                "compare_mode": False,
                "flagged_count": 0,
            }

        # Verify primary engine availability before starting
        if not translator.is_available():
            inst = translator.get_installation_instructions((norm_src, norm_tgt))
            raise TranslatorNotAvailableError(
                f"Translation engine '{translator.get_name()}' is not installed or available.",
                instructions=inst,
            )

        # Verify primary language pair support before starting
        if not translator.is_pair_supported(norm_src, norm_tgt):
            inst = translator.get_installation_instructions((norm_src, norm_tgt))
            from_name = get_language_display_name(norm_src)
            to_name = get_language_display_name(norm_tgt)
            if norm_src == "eng" and norm_tgt == "hin":
                err_msg = "English to Hindi offline translation model is not installed."
            else:
                err_msg = f"{from_name} to {to_name} offline translation model is not installed."
            raise LanguagePairNotSupportedError(
                norm_src, norm_tgt,
                message=err_msg,
                instructions=inst,
            )

        # If Compare Mode requested, verify secondary engine availability
        effective_compare_mode = False
        if compare_mode and secondary_translator is not None:
            if secondary_translator.is_available() and secondary_translator.is_pair_supported(norm_src, norm_tgt):
                effective_compare_mode = True

        recovery_path = get_translation_recovery_path(
            doc_id,
            target_lang=norm_tgt,
            context=ctx,
            storage_manager=storage_manager,
        )
        recovered_by_page = (
            load_translation_recovery(
                recovery_path,
                expected_source_lang=norm_src,
                expected_target_lang=norm_tgt,
                context=ctx,
            )
            if resume_from_recovery
            else {}
        )

        translated_pages: List[Dict[str, Any]] = []
        seen_page_nums: set = set()
        any_pivoted = False
        pivot_notes = set()
        start_time = time.time()
        gm = GlossaryManager(domain_profile=profile)
        cm = ConsistencyMemory(
            glossary_manager=gm,
            source_lang=norm_src,
            target_lang=norm_tgt,
            domain_profile=profile,
        )
        newly_translated_since_ckpt = 0
        resumed_count = 0

        for idx, page in enumerate(pages):
            p_num = page.get("page_number", page.get("page_num", idx + 1))
            if p_num in seen_page_nums:
                # Guard against accidental duplicate page entries in input
                continue
            seen_page_nums.add(p_num)

            if p_num in recovered_by_page:
                trans_p = recovered_by_page[p_num]
                resumed_count += 1
            else:
                trans_p = translate_page(
                    page,
                    norm_src,
                    norm_tgt,
                    translator,
                    secondary_translator=secondary_translator if effective_compare_mode else None,
                    compare_mode=effective_compare_mode,
                    agreement_threshold=agreement_threshold,
                    glossary_manager=gm,
                    consistency_memory=cm,
                    domain_profile=profile,
                )
                newly_translated_since_ckpt += 1

            translated_pages.append(trans_p)
            if trans_p.get("was_pivoted"):
                any_pivoted = True
                if trans_p.get("pivot_notice"):
                    pivot_notes.add(trans_p.get("pivot_notice"))

            completed = len(translated_pages)
            elapsed = time.time() - start_time
            avg_per_p = elapsed / max(1, completed)
            eta_sec = max(0, total_pages - completed) * avg_per_p

            if progress_callback:
                progress_callback(trans_p, completed, total_pages, eta_sec)

            if newly_translated_since_ckpt >= TRANSLATION_RECOVERY_INTERVAL:
                rec_payload: Dict[str, Any] = {
                    "doc_id": doc_id,
                    "source_lang": norm_src,
                    "target_lang": norm_tgt,
                    "domain_profile": profile,
                    "total_pages": total_pages,
                    "completed": completed,
                    "primary_engine": translator.get_name(),
                    "compare_mode": effective_compare_mode,
                    "pages": translated_pages,
                }
                if ctx is not None:
                    rec_payload["tenant_id"] = ctx.tenant_id
                    if ctx.job_id:
                        rec_payload["job_id"] = ctx.job_id
                save_translation_recovery(recovery_path, rec_payload)
                newly_translated_since_ckpt = 0

            if completed % 20 == 0:
                gc.collect()

        remove_translation_recovery(recovery_path)
        full_text = "\n\n--- Page Break ---\n\n".join(p["translated_text"] for p in translated_pages)
        flagged_pages = [p for p in translated_pages if p.get("comparison") and p["comparison"].get("is_flagged")]

        return {
            "success": True,
            "page_count": len(translated_pages),
            "translated_pages": translated_pages,
            "full_translated_text": full_text,
            "primary_engine": translator.get_name(),
            "was_pivoted": any_pivoted,
            "pivot_notice": " ".join(pivot_notes),
            "skipped": False,
            "compare_mode": effective_compare_mode,
            "flagged_count": len(flagged_pages),
            "resumed_pages": resumed_count,
            "domain_profile": profile,
            "elapsed_seconds": time.time() - start_time,
        }

    if ctx is not None:
        with tenant_job_scope(ctx):
            return _execute()
    return _execute()


class TranslationJobError(Exception):
    """Structured error raised by `run_translation_job` with optional user instructions."""

    def __init__(self, message: str, instructions: str = ""):
        super().__init__(message)
        self.message = message
        self.instructions = instructions


def _cleanup_translation_recovery_files(
    recovery_path: Path,
    doc_id: str,
    ctx: Optional[TenantJobContext],
) -> None:
    remove_translation_recovery(recovery_path)
    # In desktop mode without tenant context, also clean legacy non-lang recovery path
    # if it exists (preserving desktop clear/cancel semantics).
    if ctx is None and not is_server_mode():
        legacy_path = get_translation_recovery_path(doc_id)
        if legacy_path != recovery_path:
            remove_translation_recovery(legacy_path)


def run_translation_job(
    pages: List[Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    *,
    translator: Optional[Translator] = None,
    secondary_translator: Optional[Translator] = None,
    compare_mode: bool = False,
    agreement_threshold: float = 0.60,
    doc_id: str = "doc",
    pdf_path: Optional[str] = None,
    blocks_by_page: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    resume_from_recovery: bool = True,
    post_editor: Optional[Any] = None,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    progress_cb: Optional[Callable[[Dict[str, Any], int, int, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    extra_glossary: Optional[Dict[str, str]] = None,
    book_context: str = "",
) -> Dict[str, Any]:
    """
    Headless, PySide6-free document translation runner reusable by desktop QThread
    wrappers, FastAPI backends, and Celery background workers.

    - Enforces `resolve_tenant_context(..., require_in_server_mode=True, require_job=True)`
      and executes strictly inside `tenant_job_scope(ctx)` when a context is active.
    - Preserves glossary, domain profiles, consistency memory, IndicTrans2 routing,
      checkpoint recovery, and recovery file cleanup.
    - Calls `progress_cb(page_dict, completed, total_pages, eta_sec)` after each page.
    - Checks `cancel_check()` before each page; returns partial results with
      `was_cancelled=True` when cancelled.
    - Raises `TenantIsolationError` or `TranslationJobError` on fatal/pre-flight errors.
    """
    norm_source = normalize_language_code(source_lang) or source_lang.lower().strip()
    norm_target = normalize_language_code(target_lang) or target_lang.lower().strip()
    norm_profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)
    primary_translator = translator or get_translator("indictrans2")
    blocks_map: Dict[int, List[Dict[str, Any]]] = dict(blocks_by_page) if blocks_by_page else {}
    effective_ctx = tenant_context if tenant_context is not None else get_current_tenant_context()

    ctx = resolve_tenant_context(
        effective_ctx,
        require_in_server_mode=True,
        require_job=True,
    )

    def _is_cancelled() -> bool:
        return bool(cancel_check and cancel_check())

    def _execute() -> Dict[str, Any]:
        nonlocal blocks_map
        total_pages = len(pages)
        if total_pages == 0:
            return {
                "success": True,
                "page_count": 0,
                "translated_pages": [],
                "full_translated_text": "",
                "was_pivoted": False,
                "skipped": False,
                "compare_mode": compare_mode,
                "flagged_count": 0,
                "was_cancelled": False,
            }

        # Skip if source == target
        if norm_source == norm_target:
            same_pages = [
                translate_page(p, norm_source, norm_target, primary_translator, domain_profile=norm_profile)
                for p in pages
            ]
            full_text = "\n\n--- Page Break ---\n\n".join(p["translated_text"] for p in same_pages)
            return {
                "success": True,
                "page_count": total_pages,
                "translated_pages": same_pages,
                "full_translated_text": full_text,
                "was_pivoted": False,
                "skipped": True,
                "message": f"Source and target languages are both '{norm_source}'. Translation skipped.",
                "compare_mode": False,
                "flagged_count": 0,
                "was_cancelled": False,
            }

        # Verify primary engine availability before starting
        if not primary_translator.is_available():
            inst = primary_translator.get_installation_instructions((norm_source, norm_target))
            raise TranslationJobError(
                f"Translation engine '{primary_translator.get_name()}' is not installed or available.",
                inst,
            )

        # Verify primary language pair support before starting page processing
        if not primary_translator.is_pair_supported(norm_source, norm_target):
            inst = primary_translator.get_installation_instructions((norm_source, norm_target))
            from_name = get_language_display_name(norm_source)
            to_name = get_language_display_name(norm_target)
            if norm_source == "eng" and norm_target == "hin":
                err_msg = "English to Hindi offline translation model is not installed."
            else:
                err_msg = f"{from_name} to {to_name} offline translation model is not installed."
            raise TranslationJobError(err_msg, inst)

        # Evaluate effective compare mode
        effective_compare = False
        if compare_mode and secondary_translator is not None:
            if secondary_translator.is_available() and secondary_translator.is_pair_supported(norm_source, norm_target):
                effective_compare = True

        recovery_path = get_translation_recovery_path(
            doc_id,
            target_lang=norm_target,
            context=ctx,
            storage_manager=storage_manager,
        )
        recovered_by_page = (
            load_translation_recovery(
                recovery_path,
                expected_source_lang=norm_source,
                expected_target_lang=norm_target,
                context=ctx,
            )
            if resume_from_recovery
            else {}
        )

        translated_pages: List[Dict[str, Any]] = []
        seen_page_nums: set = set()
        any_pivoted = False
        pivot_notes = set()
        start_time = time.time()
        from translation.unified_glossary import resolve_unified_glossary
        _base_gm = GlossaryManager(domain_profile=norm_profile)
        _term_db_p = (
            (storage_manager.base_dir / "book_terminology.db")
            if (storage_manager is not None and getattr(storage_manager, "base_dir", None) is not None)
            else None
        )
        _unified_gloss = resolve_unified_glossary(
            source_lang=norm_source,
            target_lang=norm_target,
            domain_profile=norm_profile,
            glossary_manager=_base_gm,
            tenant_id=(ctx.tenant_id if ctx is not None else None),
            book_context=book_context or doc_id,
            terminology_db_path=_term_db_p,
            extra_glossary=extra_glossary,
        )
        gm = GlossaryManager(
            domain_profile=norm_profile,
            extra_glossary=_unified_gloss.terms if _unified_gloss.has_terms else None,
        )
        cm = ConsistencyMemory(
            glossary_manager=gm,
            source_lang=norm_source,
            target_lang=norm_target,
            domain_profile=norm_profile,
        )
        if len(pages) >= 2 and norm_source == "eng" and norm_target != "eng" and primary_translator is not None:
            try:
                from translation.consistency_memory import build_two_track_book_glossary_lock
                _lock_persist = (
                    recovery_path.parent / f"glossary_lock_{doc_id}_{norm_target}.json"
                    if recovery_path is not None
                    else None
                )

                def _tr_book_entities(ent_list: List[str]) -> List[str]:
                    if hasattr(primary_translator, "translate_batch"):
                        return [
                            o.translated_text
                            for o in primary_translator.translate_batch(
                                ent_list, source=norm_source, target=norm_target, max_length=128
                            )
                        ]
                    return [
                        primary_translator.translate(e, norm_source, norm_target).translated_text
                        for e in ent_list
                    ]

                _book_lock = build_two_track_book_glossary_lock(
                    pages,
                    source_lang=norm_source,
                    target_lang=norm_target,
                    translate_terms_fn=_tr_book_entities,
                    user_overrides=dict(extra_glossary or {}) or None,
                    persist_path=_lock_persist,
                    max_entities=40,
                )
                if _book_lock.get("track2_entities"):
                    cm.update_entity_locks(_book_lock["track2_entities"])
                    _unified_gloss.merge_updates(_book_lock["track2_entities"], layer=2, as_entity_lock=True)
                    gm = GlossaryManager(
                        domain_profile=norm_profile,
                        extra_glossary=_unified_gloss.terms,
                    )
            except Exception as _gl_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_gl
                _rec_gl("translation.translation_pipeline", "pass0_book_glossary_lock", _gl_exc, severity="debug")

        # Wire post-editor ONLY for Hindi target:
        # - Desktop mode: preserves automatic local Ollama post-editor when no custom post-editor supplied.
        # - Server mode: NEVER auto-wires localhost Ollama; only uses an explicitly injected
        #   admin-approved post-editor (validated inside HindiPostEditor).
        active_post_editor = None
        if norm_target == "hin":
            if post_editor is not None:
                active_post_editor = post_editor
            elif not is_server_mode():
                try:
                    from services.post_editor import HindiPostEditor
                    from services.ai_provider import LocalServerProvider
                    provider = LocalServerProvider(base_url="http://localhost:11434/v1", model_name="qwen2.5:3b-instruct")
                    active_post_editor = HindiPostEditor(
                        provider=provider,
                        glossary_manager=gm,
                        enabled=True,
                        domain_profile=norm_profile,
                    )
                except Exception:
                    active_post_editor = None

        # Wire block preparer and translation units if pdf_path is available
        # Attribute PDF block/layout extraction to `ocr` (Parse/Layout stage) when profiler is active
        from services.gpu_stage_profiler import active_profiler_stage

        units_data = None
        units_dirty = False
        if pdf_path and Path(pdf_path).is_file():
            with active_profiler_stage("ocr"):
                try:
                    import pymupdf as fitz
                    from extractors.block_preparer import (
                        UNIT_FORMAT,
                        build_document_translation_units_from_path,
                        prepare_document_blocks,
                    )
                    from services.cache_manager import load_document_units, save_document_units
                    units_data = load_document_units(
                        pdf_path,
                        target_lang=norm_target,
                        context=ctx,
                        storage_manager=storage_manager,
                    )
                    # Units saved by an earlier version hold the next page's text on the page before it.
                    if not units_data or units_data.get("unit_format") != UNIT_FORMAT:
                        units_data = build_document_translation_units_from_path(str(pdf_path))
                        save_document_units(
                            pdf_path,
                            units_data,
                            target_lang=norm_target,
                            context=ctx,
                            storage_manager=storage_manager,
                        )
                    # Avoid loading duplicate blocks_by_page into RAM when units_data already covers pages
                    if not blocks_map and not (units_data and units_data.get("pages")):
                        doc = fitz.open(pdf_path)
                        blocks_map = prepare_document_blocks(doc)
                        doc.close()
                except TenantIsolationError:
                    _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                    raise
                except Exception:
                    blocks_map = {}

        newly_translated_since_ckpt = 0
        resumed_count = 0

        from services.pipeline_controller import active_cancel_check_scope

        eff_pipeline_bs = resolve_pipeline_batch_size(primary_translator)
        try:
            window_pages_cap = max(1, int(os.environ.get("LOCALAI_TRANSLATION_PAGE_WINDOW", "20")))
        except ValueError:
            window_pages_cap = 20

        # Pre-attach `units` (or synthesized OCR paragraph units on scanned/cover PDF pages)
        # so multi-page windows can pool & length-sort all units across `window_pages_cap` pages!
        for idx_prep, pg_prep in enumerate(pages):
            p_num_prep = pg_prep.get("page_number", pg_prep.get("page_num", idx_prep + 1))
            if p_num_prep in recovered_by_page:
                continue
            if units_data and str(p_num_prep) in units_data.get("pages", {}) and units_data["pages"][str(p_num_prep)]:
                pg_prep["units"] = units_data["pages"][str(p_num_prep)]
            elif not pg_prep.get("units") and not pg_prep.get("blocks"):
                if blocks_map and p_num_prep in blocks_map and blocks_map[p_num_prep]:
                    pg_prep["blocks"] = blocks_map[p_num_prep]
                elif units_data is not None and str(pg_prep.get("text") or "").strip():
                    _joined_ocr, _ = clean_and_join_lines(str(pg_prep.get("text") or ""))
                    _ocr_paras = [pr.strip() for pr in (_joined_ocr or str(pg_prep.get("text") or "")).split("\n\n") if pr.strip()]
                    if _ocr_paras:
                        pg_prep["units"] = [
                            {
                                "unit_id": f"p{p_num_prep}_ocr_u{u_i}",
                                "block_type": "paragraph",
                                "english_text": pr_txt,
                                "is_translatable": True,
                            }
                            for u_i, pr_txt in enumerate(_ocr_paras)
                        ]

        # One bad page must not cost a whole paid run, but a model that is not working must still stop the job.
        failed_pages: set = set()
        failed_pages_lock = threading.Lock()

        def _keep_open_for_review(p_num_f: int, page_f: Dict[str, Any], reason: str) -> bool:
            """Marks a page without a usable translation for review. False when too many pages (5%) are bad."""
            with failed_pages_lock:
                failed_pages.add(p_num_f)
                too_many = len(failed_pages) > total_pages // 20
            if too_many:
                return False
            page_f["needs_manual_review"] = True
            page_f["manual_review_reason"] = "page_not_translated"
            log_human_review_flag(p_num_f, "Page not translated", reason)
            return True

        def _text_is_on_page_before(page_f: Dict[str, Any]) -> bool:
            return not page_f.get("translated_text") and has_continuation(page_f.get("units") or [])

        def _untranslated_page(p_num_f: int, page_f: Dict[str, Any], reason: str) -> Optional[Dict[str, Any]]:
            """The page to continue with when the engine failed on it alone, or None to stop the job."""
            source_text = page_f.get("text") or ""
            result = {
                "page_number": p_num_f,
                "original_text": source_text,
                "translated_text": "",
                "source_language": norm_source,
                "target_language": norm_target,
                "engine": primary_translator.get_name(),
                "was_pivoted": False,
                "pivot_notice": "",
                "word_count": 0,
                "char_count": 0,
                "sanity_report": evaluate_translation_sanity(source_text, "", norm_source, norm_target),
                "quality_report": HindiQualityReport(
                    is_valid=False,
                    issues=[QualityIssue("page_not_translated", reason, "", "error")],
                    page_number=p_num_f,
                ),
                "comparison": None,
            }
            return result if _keep_open_for_review(p_num_f, result, reason) else None

        def _consume_single_page(
            idx: int,
            page: Dict[str, Any],
            active_win_cache: Optional[Dict[str, str]],
        ) -> bool:
            nonlocal any_pivoted, resumed_count, newly_translated_since_ckpt, units_dirty
            if pause_wait is not None and not pause_wait():
                return False
            if _is_cancelled():
                return False

            p_num = page.get("page_number", page.get("page_num", idx + 1))
            if p_num in seen_page_nums:
                return True
            seen_page_nums.add(p_num)

            if p_num in recovered_by_page:
                trans_p = recovered_by_page[p_num]
                resumed_count += 1
            else:
                if units_data and str(p_num) in units_data.get("pages", {}) and units_data["pages"][str(p_num)]:
                    page["units"] = units_data["pages"][str(p_num)]
                elif not page.get("units") and not page.get("blocks") and blocks_map and p_num in blocks_map:
                    page["blocks"] = blocks_map[p_num]

                try:
                    with active_cancel_check_scope(_is_cancelled):
                        trans_p = translate_page(
                            page,
                            norm_source,
                            norm_target,
                            primary_translator,
                            secondary_translator=secondary_translator if effective_compare else None,
                            compare_mode=effective_compare,
                            agreement_threshold=agreement_threshold,
                            glossary_manager=gm,
                            consistency_memory=cm,
                            post_editor=active_post_editor,
                            domain_profile=norm_profile,
                            masked_translation_cache=active_win_cache if active_win_cache else None,
                        )
                    if _is_cancelled():
                        # Zero-write-after-stop guarantee: discard in-flight page if Stop fired mid-page
                        return False
                    if units_data and trans_p.get("units"):
                        units_data["pages"][str(p_num)] = trans_p["units"]
                        units_dirty = True
                    # Phase 16: Target-Script Guard — fail loudly if non-Latin output stayed untranslated
                    if norm_source != norm_target and not trans_p.get("skipped") and not _text_is_on_page_before(trans_p):
                        script_chk = verify_target_script(
                            trans_p.get("original_text", page.get("text", "")),
                            trans_p.get("translated_text", ""),
                            norm_source,
                            norm_target,
                            min_ratio=0.05,
                        )
                        if not script_chk["ok"] and not _keep_open_for_review(p_num, trans_p, script_chk["reason"]):
                            _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                            raise TranslationJobError(
                                f"Translation script verification failed on page {p_num} "
                                f"({norm_source} -> {norm_target}, engine={primary_translator.get_name()}): "
                                f"{script_chk['reason']}",
                                "Check that the selected translation model weights are installed or switch to a ready model in the sidebar and run 'Test Translation Model'.",
                            )
                    newly_translated_since_ckpt += 1
                except JobCancelledByUser:
                    return False
                except (TenantIsolationError, TranslationJobError):
                    _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                    raise
                except TranslationError as te:
                    untranslated = _untranslated_page(p_num, page, str(te))
                    if untranslated is None:
                        _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                        raise TranslationJobError(
                            f"Translation engine error on page {p_num} ({norm_source} -> {norm_target}, "
                            f"engine={primary_translator.get_name()}): {te}",
                            "Verify model weights are installed or switch to another ready translation model.",
                        ) from te
                    trans_p = untranslated
                except Exception as e:
                    from services.post_editor import _is_security_provider_error
                    if is_server_mode() and _is_security_provider_error(e):
                        _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                        raise TranslationJobError(str(e), "") from e
                    log_human_review_flag(
                        p_num,
                        f"Translation Worker Exception: {str(e)}",
                        f"Engine: {primary_translator.get_name()}"
                    )
                    trans_p = {
                        "page_number": p_num,
                        "original_text": page.get("text", ""),
                        "translated_text": f"[Translation error on page {p_num}: {str(e)}]",
                        "source_language": norm_source,
                        "target_language": norm_target,
                        "engine": primary_translator.get_name(),
                        "was_pivoted": False,
                        "pivot_notice": "",
                        "word_count": 0,
                        "char_count": 0,
                        "sanity_report": evaluate_translation_sanity("", "", norm_source, norm_target),
                        "quality_report": HindiQualityReport(
                            is_valid=False,
                            issues=[QualityIssue("worker_exception", str(e), "", "error")],
                            page_number=p_num
                        ),
                        "comparison": None,
                        "error": str(e),
                    }

            translated_pages.append(trans_p)
            if trans_p.get("was_pivoted"):
                any_pivoted = True
                if trans_p.get("pivot_notice"):
                    pivot_notes.add(trans_p.get("pivot_notice"))

            completed = len(translated_pages)
            elapsed = time.time() - start_time
            avg_per_p = elapsed / max(1, completed)
            eta_sec = max(0, total_pages - completed) * avg_per_p

            if progress_cb is not None:
                progress_cb(trans_p, completed, total_pages, eta_sec)

            # Flush recovery checkpoint & batched units.json every TRANSLATION_RECOVERY_INTERVAL newly translated pages
            if newly_translated_since_ckpt >= TRANSLATION_RECOVERY_INTERVAL:
                try:
                    rec_payload: Dict[str, Any] = {
                        "doc_id": doc_id,
                        "source_lang": norm_source,
                        "target_lang": norm_target,
                        "domain_profile": norm_profile,
                        "total_pages": total_pages,
                        "completed": completed,
                        "primary_engine": primary_translator.get_name(),
                        "compare_mode": effective_compare,
                        "pages": translated_pages,
                    }
                    if ctx is not None:
                        rec_payload["tenant_id"] = ctx.tenant_id
                        if ctx.job_id:
                            rec_payload["job_id"] = ctx.job_id
                    save_translation_recovery(recovery_path, rec_payload)
                    if units_dirty and units_data and pdf_path:
                        from services.cache_manager import save_document_units
                        save_document_units(
                            pdf_path,
                            units_data,
                            target_lang=norm_target,
                            context=ctx,
                            storage_manager=storage_manager,
                        )
                        units_dirty = False
                    newly_translated_since_ckpt = 0
                except Exception as ckpt_err:
                    _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                    raise TranslationJobError(str(ckpt_err), "") from ckpt_err

            if completed % 20 == 0:
                gc.collect()
            return True

        # Phase 5: Overlapped CPU <-> GPU Bounded-Queue Window Execution when >= 2 windows exist
        use_overlapped_windows = (
            not effective_compare
            and hasattr(primary_translator, "translate_batch")
            and eff_pipeline_bs >= 8
            and len(pages) > window_pages_cap
        )
        if use_overlapped_windows:
            import contextvars
            from concurrent.futures import ThreadPoolExecutor
            from services.streaming_book_pipeline import run_overlapped_window_translation

            page_windows: List[List[Tuple[int, Dict[str, Any]]]] = [
                [(st_w + off_w, pg_w) for off_w, pg_w in enumerate(pages[st_w : st_w + window_pages_cap])]
                for st_w in range(0, len(pages), window_pages_cap)
            ]
            _cpu_post_w = max(2, min(10, (os.cpu_count() or 4) // 2))
            _ckpt_interval_ov = max(TRANSLATION_RECOVERY_INTERVAL, 50)

            def _prep_win(win_pairs: List[Tuple[int, Dict[str, Any]]]) -> List[str]:
                active_pgs = [
                    pg_w
                    for idx_w, pg_w in win_pairs
                    if pg_w.get("page_number", pg_w.get("page_num", idx_w + 1)) not in recovered_by_page
                    and pg_w.get("units")
                ]
                return collect_window_unique_masked_units(
                    active_pgs,
                    glossary_manager=gm,
                    source_lang=norm_source,
                    target_lang=norm_target,
                    domain_profile=norm_profile,
                )

            def _gpu_win(unique_masked: List[str]) -> Dict[str, str]:
                return execute_window_gpu_batches(
                    unique_masked,
                    translator=primary_translator,
                    source_lang=norm_source,
                    target_lang=norm_target,
                    batch_size=eff_pipeline_bs,
                )

            def _post_page_worker(
                idx_w: int,
                pg_w: Dict[str, Any],
                win_cache: Dict[str, str],
            ) -> Tuple[int, int, Optional[Dict[str, Any]], bool]:
                p_num_w = pg_w.get("page_number", pg_w.get("page_num", idx_w + 1))
                if p_num_w in recovered_by_page:
                    return idx_w, p_num_w, recovered_by_page[p_num_w], True
                if units_data and str(p_num_w) in units_data.get("pages", {}) and units_data["pages"][str(p_num_w)]:
                    pg_w["units"] = units_data["pages"][str(p_num_w)]
                elif not pg_w.get("units") and not pg_w.get("blocks") and blocks_map and p_num_w in blocks_map:
                    pg_w["blocks"] = blocks_map[p_num_w]
                with active_cancel_check_scope(_is_cancelled):
                    tp_w = translate_page(
                        pg_w,
                        norm_source,
                        norm_target,
                        primary_translator,
                        secondary_translator=None,
                        compare_mode=False,
                        agreement_threshold=agreement_threshold,
                        glossary_manager=gm,
                        consistency_memory=cm,
                        post_editor=active_post_editor,
                        domain_profile=norm_profile,
                        masked_translation_cache=win_cache if win_cache else None,
                    )
                if norm_source != norm_target and not tp_w.get("skipped") and not _text_is_on_page_before(tp_w):
                    sc_w = verify_target_script(
                        tp_w.get("original_text", pg_w.get("text", "")),
                        tp_w.get("translated_text", ""),
                        norm_source,
                        norm_target,
                        min_ratio=0.05,
                    )
                    if not sc_w["ok"] and not _keep_open_for_review(p_num_w, tp_w, sc_w["reason"]):
                        raise TranslationJobError(
                            f"Translation script verification failed on page {p_num_w} "
                            f"({norm_source} -> {norm_target}, engine={primary_translator.get_name()}): "
                            f"{sc_w['reason']}",
                            "Check that the selected translation model weights are installed or switch to a ready model in the sidebar and run 'Test Translation Model'.",
                        )
                return idx_w, p_num_w, tp_w, False

            with ThreadPoolExecutor(max_workers=_cpu_post_w, thread_name_prefix="phase5-post") as _post_pool:

                def _consume_win(
                    _win_idx: int,
                    win_pairs: List[Tuple[int, Dict[str, Any]]],
                    win_cache: Dict[str, str],
                ) -> bool:
                    nonlocal any_pivoted, resumed_count, newly_translated_since_ckpt, units_dirty
                    if pause_wait is not None and not pause_wait():
                        return False
                    if _is_cancelled():
                        return False
                    dedup_pairs: List[Tuple[int, Dict[str, Any]]] = []
                    for idx_w, pg_w in win_pairs:
                        pn_w = pg_w.get("page_number", pg_w.get("page_num", idx_w + 1))
                        if pn_w in seen_page_nums:
                            continue
                        seen_page_nums.add(pn_w)
                        dedup_pairs.append((idx_w, pg_w))
                    if not dedup_pairs:
                        return True
                    futs = [
                        _post_pool.submit(
                            contextvars.copy_context().run,
                            _post_page_worker,
                            idx_w,
                            pg_w,
                            win_cache,
                        )
                        for idx_w, pg_w in dedup_pairs
                    ]
                    ordered_outcomes: List[Tuple[int, int, Dict[str, Any], bool]] = []
                    for (idx_w, pg_w), fut in zip(dedup_pairs, futs):
                        pn_w = pg_w.get("page_number", pg_w.get("page_num", idx_w + 1))
                        try:
                            _, _, tp_w, was_rec = fut.result()
                            assert tp_w is not None
                            ordered_outcomes.append((idx_w, pn_w, tp_w, was_rec))
                        except JobCancelledByUser:
                            return False
                        except (TenantIsolationError, TranslationJobError):
                            _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                            raise
                        except TranslationError as te_w:
                            untranslated = _untranslated_page(pn_w, pg_w, str(te_w))
                            if untranslated is None:
                                _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                                raise TranslationJobError(
                                    f"Translation engine error on page {pn_w} ({norm_source} -> {norm_target}, "
                                    f"engine={primary_translator.get_name()}): {te_w}",
                                    "Verify model weights are installed or switch to another ready translation model.",
                                ) from te_w
                            ordered_outcomes.append((idx_w, pn_w, untranslated, False))
                        except Exception as exc_w:
                            from services.post_editor import _is_security_provider_error
                            if is_server_mode() and _is_security_provider_error(exc_w):
                                _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                                raise TranslationJobError(str(exc_w), "") from exc_w
                            log_human_review_flag(
                                pn_w,
                                f"Translation Worker Exception: {str(exc_w)}",
                                f"Engine: {primary_translator.get_name()}",
                            )
                            ordered_outcomes.append((
                                idx_w,
                                pn_w,
                                {
                                    "page_number": pn_w,
                                    "original_text": pg_w.get("text", ""),
                                    "translated_text": f"[Translation error on page {pn_w}: {str(exc_w)}]",
                                    "source_language": norm_source,
                                    "target_language": norm_target,
                                    "engine": primary_translator.get_name(),
                                    "was_pivoted": False,
                                    "pivot_notice": "",
                                    "word_count": 0,
                                    "char_count": 0,
                                    "sanity_report": evaluate_translation_sanity("", "", norm_source, norm_target),
                                    "quality_report": HindiQualityReport(
                                        is_valid=False,
                                        issues=[QualityIssue("worker_exception", str(exc_w), "", "error")],
                                        page_number=pn_w,
                                    ),
                                    "comparison": None,
                                    "error": str(exc_w),
                                },
                                False,
                            ))

                    if _is_cancelled():
                        return False

                    for _, pn_w, tp_w, was_rec in ordered_outcomes:
                        if was_rec:
                            resumed_count += 1
                        else:
                            if units_data and tp_w.get("units"):
                                units_data["pages"][str(pn_w)] = tp_w["units"]
                                units_dirty = True
                            newly_translated_since_ckpt += 1
                        translated_pages.append(tp_w)
                        if tp_w.get("was_pivoted"):
                            any_pivoted = True
                            if tp_w.get("pivot_notice"):
                                pivot_notes.add(tp_w.get("pivot_notice"))
                        completed = len(translated_pages)
                        elapsed = time.time() - start_time
                        avg_per_p = elapsed / max(1, completed)
                        eta_sec = max(0, total_pages - completed) * avg_per_p
                        if progress_cb is not None:
                            progress_cb(tp_w, completed, total_pages, eta_sec)

                    if newly_translated_since_ckpt >= _ckpt_interval_ov:
                        try:
                            rec_payload_ov: Dict[str, Any] = {
                                "doc_id": doc_id,
                                "source_lang": norm_source,
                                "target_lang": norm_target,
                                "domain_profile": norm_profile,
                                "total_pages": total_pages,
                                "completed": len(translated_pages),
                                "primary_engine": primary_translator.get_name(),
                                "compare_mode": effective_compare,
                                "pages": translated_pages,
                            }
                            if ctx is not None:
                                rec_payload_ov["tenant_id"] = ctx.tenant_id
                                if ctx.job_id:
                                    rec_payload_ov["job_id"] = ctx.job_id
                            save_translation_recovery(recovery_path, rec_payload_ov)
                            newly_translated_since_ckpt = 0
                        except Exception as ckpt_err_ov:
                            _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                            raise TranslationJobError(str(ckpt_err_ov), "") from ckpt_err_ov
                    return True

                _cpu_prep_w = max(2, min(6, (os.cpu_count() or 4) // 3))
                try:
                    run_overlapped_window_translation(
                        page_windows,  # type: ignore[arg-type]
                        prepare_window_fn=_prep_win,  # type: ignore[arg-type]
                        gpu_translate_window_fn=_gpu_win,
                        consume_window_fn=_consume_win,  # type: ignore[arg-type]
                        cancel_check=_is_cancelled,
                        pause_wait=pause_wait,
                        queue_maxsize=8,
                        prep_workers=_cpu_prep_w,
                    )
                except JobCancelledByUser:
                    pass
                except (TenantIsolationError, TranslationJobError):
                    _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                    raise
                except TranslationError as te_ov:
                    _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                    raise TranslationJobError(
                        f"Overlapped window translation error ({norm_source} -> {norm_target}, "
                        f"engine={primary_translator.get_name()}): {te_ov}",
                        "Verify model weights are installed or switch to another ready translation model.",
                    ) from te_ov
        else:
            window_masked_cache: Dict[str, str] = {}
            next_window_start = 0
            for idx, page in enumerate(pages):
                if pause_wait is not None and not pause_wait():
                    break
                if _is_cancelled():
                    break
                if (
                    not effective_compare
                    and hasattr(primary_translator, "translate_batch")
                    and idx >= next_window_start
                ):
                    win_slice = [
                        pg_w
                        for off_w, pg_w in enumerate(pages[idx : idx + window_pages_cap])
                        if pg_w.get("page_number", pg_w.get("page_num", idx + off_w + 1)) not in recovered_by_page
                        and pg_w.get("units")
                    ]
                    next_window_start = idx + window_pages_cap
                    if len(win_slice) >= 1 and eff_pipeline_bs >= 8:
                        try:
                            with active_cancel_check_scope(_is_cancelled):
                                window_masked_cache = prebatch_window_units(
                                    win_slice,
                                    translator=primary_translator,
                                    glossary_manager=gm,
                                    source_lang=norm_source,
                                    target_lang=norm_target,
                                    domain_profile=norm_profile,
                                    batch_size=eff_pipeline_bs,
                                )
                        except JobCancelledByUser:
                            break
                        except (TenantIsolationError, TranslationJobError):
                            _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                            raise
                        except TranslationError as te_win:
                            _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                            raise TranslationJobError(
                                f"Window batch translation error around page {idx + 1} ({norm_source} -> {norm_target}, "
                                f"engine={primary_translator.get_name()}): {te_win}",
                                "Verify model weights are installed or switch to another ready translation model.",
                            ) from te_win
                if not _consume_single_page(idx, page, window_masked_cache):
                    break

        # Final flush of batched units.json if any pages updated since last checkpoint
        if units_dirty and units_data and pdf_path:
            try:
                from services.cache_manager import save_document_units
                save_document_units(
                    pdf_path,
                    units_data,
                    target_lang=norm_target,
                    context=ctx,
                    storage_manager=storage_manager,
                )
            except TenantIsolationError:
                _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
                raise

        cancelled_now = _is_cancelled()
        _finish_shared_paragraphs(
            translated_pages,
            lambda text: ""
            if cancelled_now
            else primary_translator.translate(text, norm_source, norm_target).translated_text,
            norm_source,
            norm_target,
            norm_profile,
        )

        full_text = "\n\n--- Page Break ---\n\n".join(p["translated_text"] for p in translated_pages)
        flagged_pages = [p for p in translated_pages if p.get("comparison") and p["comparison"].get("is_flagged")]

        result_payload = {
            "success": True,
            "page_count": len(translated_pages),
            "completed_count": len(translated_pages),
            "translated_pages": translated_pages,
            "full_translated_text": full_text,
            "primary_engine": primary_translator.get_name(),
            "was_pivoted": any_pivoted,
            "pivot_notice": " ".join(pivot_notes),
            "compare_mode": effective_compare,
            "flagged_count": len(flagged_pages),
            "resumed_pages": resumed_count,
            "domain_profile": norm_profile,
            "was_cancelled": cancelled_now,
            "elapsed_seconds": time.time() - start_time,
            "skipped": False,
        }

        # Always clean up active document's recovery checkpoint on finish or cancellation
        _cleanup_translation_recovery_files(recovery_path, doc_id, ctx)
        return result_payload

    if ctx is not None:
        with tenant_job_scope(ctx):
            return _execute()
    return _execute()


if _HAS_PYSIDE6:
    class TranslationWorkerThread(QThread):
        """
        Desktop PySide6 QThread compatibility wrapper delegating to `run_translation_job`.
        Preserves all Qt signals, cancellation behavior, and TenantJobContext propagation.
        """
        page_translated = Signal(dict, int, int, float)   # (page_dict, completed, total, eta_sec)
        translation_finished = Signal(dict)              # full_result
        translation_cancelled = Signal(dict)             # partial_result
        translation_error = Signal(str, str)             # (message, instructions)

        def __init__(
            self,
            pages: List[Dict[str, Any]],
            source_lang: str,
            target_lang: str,
            translator: Optional[Translator] = None,
            secondary_translator: Optional[Translator] = None,
            compare_mode: bool = False,
            agreement_threshold: float = 0.60,
            doc_id: str = "doc",
            pdf_path: Optional[str] = None,
            blocks_by_page: Optional[Dict[int, List[Dict[str, Any]]]] = None,
            domain_profile: str = DEFAULT_DOMAIN_PROFILE,
            resume_from_recovery: bool = True,
            post_editor: Optional[Any] = None,
            tenant_context: Optional[TenantJobContext] = None,
            storage_manager: Optional[StorageManager] = None,
            parent=None,
        ):
            super().__init__(parent)
            self.pages = pages
            self.source_lang = normalize_language_code(source_lang) or source_lang.lower().strip()
            self.target_lang = normalize_language_code(target_lang) or target_lang.lower().strip()
            self.domain_profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)
            self.resume_from_recovery = bool(resume_from_recovery)
            self.translator = translator or get_translator("indictrans2")
            self.secondary_translator = secondary_translator
            self.compare_mode = compare_mode
            self.agreement_threshold = agreement_threshold
            self.doc_id = doc_id
            self.pdf_path = pdf_path
            self.blocks_by_page = blocks_by_page or {}
            self.custom_post_editor = post_editor
            self.tenant_context: Optional[TenantJobContext] = (
                tenant_context if tenant_context is not None else get_current_tenant_context()
            )
            self.storage_manager: Optional[StorageManager] = storage_manager
            self._is_cancelled = threading.Event()

        def cancel(self):
            """Cancels translation while preserving completed pages."""
            self._is_cancelled.set()

        def is_cancelled(self) -> bool:
            return self._is_cancelled.is_set()

        def _cleanup_recovery_files(self, recovery_path: Path, ctx: Optional[TenantJobContext]):
            _cleanup_translation_recovery_files(recovery_path, self.doc_id, ctx)

        def run(self):
            """Thread entry point: delegates to headless `run_translation_job`."""
            try:
                result_payload = run_translation_job(
                    pages=self.pages,
                    source_lang=self.source_lang,
                    target_lang=self.target_lang,
                    translator=self.translator,
                    secondary_translator=self.secondary_translator,
                    compare_mode=self.compare_mode,
                    agreement_threshold=self.agreement_threshold,
                    doc_id=self.doc_id,
                    pdf_path=self.pdf_path,
                    blocks_by_page=self.blocks_by_page,
                    domain_profile=self.domain_profile,
                    resume_from_recovery=self.resume_from_recovery,
                    post_editor=self.custom_post_editor,
                    tenant_context=self.tenant_context,
                    storage_manager=self.storage_manager,
                    progress_cb=self.page_translated.emit,
                    cancel_check=self._is_cancelled.is_set,
                )
            except TranslationJobError as job_err:
                self.translation_error.emit(job_err.message, job_err.instructions)
                return
            except TenantIsolationError as sec_err:
                self.translation_error.emit(str(sec_err), "")
                return
            except Exception as err:
                self.translation_error.emit(str(err), "")
                return

            if result_payload.get("was_cancelled"):
                self.translation_cancelled.emit(result_payload)
            else:
                self.translation_finished.emit(result_payload)
else:
    class TranslationWorkerThread:  # type: ignore[no-redef]
        """Headless stub raised only if desktop QThread wrapper is instantiated without PySide6."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "PySide6 is required to instantiate TranslationWorkerThread. "
                "Use `run_translation_job(...)` in headless server/worker environments."
            )

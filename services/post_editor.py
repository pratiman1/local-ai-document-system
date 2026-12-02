"""
services/post_editor.py
-----------------------
Local LLM Post-Editing for English-to-Hindi Textbook Translation.
Coordinates with local Ollama (localhost:11434, qwen2.5:3b-instruct) by default.
Applies strict validation:
1. Rejects output if any supplied glossary term is dropped.
2. Rejects output if length is outside 70% to 140% of the draft.
3. Rejects output if it contains English prose.
4. Distinguishes visitor (आगंतुक) and guest (अतिथि).
5. Splits blocks longer than 400 characters into sentence groups before editing.
6. Single retry with stricter prompt before falling back to draft.
7. Uses redaction_manager before any cloud call, keeping offline by default.
"""

import re
import json
from typing import Dict, Any, Optional, List, Tuple
from config.settings import is_server_mode
from services.ai_provider import (
    BaseAIProvider,
    AnthropicProvider,
    OpenAIProvider,
    GeminiProvider,
    DeepSeekProvider,
    LocalServerProvider,
    GenericOpenAICompatibleProvider,
    MockAIProvider,
    AIProviderError,
    validate_provider_url,
)
from services.redaction_manager import redact_sensitive_data, restore_sensitive_data
from services.tenant_context import TenantIsolationError
from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indic_text_processor import (
    GlossaryManager,
    split_into_sentences,
    normalize_visarga_colon,
)
from translation.hindi_rules import apply_pre_editor_hindi_rules

DEV_LB = r"(?<![\u0900-\u0963\u0970-\u097F\w])"
DEV_RB = r"(?![\u0900-\u0963\u0970-\u097F\w])"

KNOWN_BAD_FORMS = [
    "छिपी जाती है",
    "छिप जाती है",
    "छिपाई जाती है",
    "जांच करें",
    "वह व्यवसाय",
    "यह व्यवसाय",
    "अस्तित्व में आगंतुकों",
    "अस्तित्व में",
    "जवाबदेही करने के लिए",
    "जारी करती है",
    "काम करने वाले हैं",
    "सर्वेक्षक",
]

CRITICAL_PRONOUNS = [
    "इसे", "उसे", "यह", "वह", "इन्हें", "उन्हें",
    "इसका", "उसका", "इसके", "उसके", "इसकी", "उसकी",
    "इसने", "उसने", "इन्होंने", "उन्होंने", "इनका", "उनका",
    "इनके", "उनके", "इनकी", "उनकी", "अपने", "अपनी", "अपना"
]

SINGULAR_PLURAL_PAIRS = [
    ("उसे", "उन्हें"),
    ("इसे", "इन्हें"),
    ("उसका", "उनका"),
    ("उसके", "उनके"),
    ("उसकी", "उनकी"),
    ("इसका", "इनका"),
    ("इसके", "इनके"),
    ("इसकी", "इनकी"),
    ("उसने", "उन्होंने"),
    ("इसने", "इन्होंने"),
    ("आगंतुक", "आगंतुकों"),
    ("अतिथि", "अतिथियों"),
]

STOPWORDS_DEV = {
    "है", "हैं", "था", "थे", "थी", "होता", "होते", "होती", "हो", "हुआ", "हुए", "हुई",
    "का", "के", "की", "को", "से", "में", "पर", "ने", "तक", "लिए", "लिये", "पे",
    "यह", "वह", "इस", "उस", "इन", "उन", "और", "या", "तो", "भी", "ही", "कि",
    "जो", "जिस", "जिन", "कैसे", "क्या", "कहाँ", "कब", "क्यों", "द्वारा", "साथ",
    "करना", "करने", "करता", "करते", "करती", "किया", "किए", "की", "जाना", "जाने",
    "जाता", "जाते", "जाती", "गया", "गए", "गई", "सकता", "सकते", "सकती", "चाहिए",
    "देना", "देने", "देता", "देते", "देती", "दिया", "दिए", "दी", "देगा", "देंगे",
    "रखना", "रखने", "रखता", "रखते", "रखती", "रखा", "रखे", "रखी",
    "होगा", "होंगे", "होगी", "रहना", "रहने", "रहता", "रहते", "रहती", "रहा", "रहे", "रही",
    "प्राथमिक", "मुख्य", "एक", "दो", "तीन", "चार", "पाँच", "अपने", "अपनी", "अपना",
    "रूप", "बारे", "तरह", "काम", "समय", "जब", "तब", "यदि", "अगर",
    "प्रमुख", "अत्यंत", "विशेष", "उचित", "सटीक", "महत्वपूर्ण", "सामान्य", "आमतौर",
    "बेहतर", "अधिक", "कम", "अन्य", "सभी", "कुल", "प्रकार", "अलावा", "दौरान", "बजाय"
}


EXACT_SYSTEM_INSTRUCTION = (
    "You are a professional Hindi editor for a hotel management textbook. "
    "You get the English source and a machine-translated Hindi draft. "
    "Fix grammar, sentence flow, postpositions, agreement, and nukta usage. "
    "Do not change any term from the supplied glossary. "
    "Use आगंतुक for visitor and अतिथि for guest. "
    "Keep sentences short and natural, as in a Hindi textbook, and avoid heavy Sanskritized words where a common word exists. "
    "Do not add or remove information. Do not summarize. "
    "Return only the corrected Hindi paragraph."
)

RETRY_SYSTEM_INSTRUCTION = (
    "You are a professional Hindi editor for a hotel management textbook. "
    "IMPORTANT: Your previous attempt was rejected. You MUST follow these rules strictly:\n"
    "1. Return ONLY the corrected Hindi paragraph without any markdown formatting, preamble, or English words.\n"
    "2. Keep every supplied glossary term exactly as written.\n"
    "3. Keep the output length close to the draft (length ratio between 0.70 and 1.40).\n"
    "4. Use आगंतुक for visitor and अतिथि for guest.\n"
    "5. Do not add or remove information. Do not summarize."
)

GENERAL_SYSTEM_INSTRUCTION = (
    "You are a professional Hindi editor. "
    "You get the source text and a machine-translated Hindi draft. "
    "Fix grammar, sentence flow, postpositions, agreement, and nukta usage. "
    "Do not change any term from the supplied glossary. "
    "Keep sentences natural and accurate without introducing domain-specific jargon. "
    "Do not add or remove information. Do not summarize. "
    "Return only the corrected Hindi paragraph."
)

GENERAL_RETRY_SYSTEM_INSTRUCTION = (
    "You are a professional Hindi editor. "
    "IMPORTANT: Your previous attempt was rejected. You MUST follow these rules strictly:\n"
    "1. Return ONLY the corrected Hindi paragraph without any markdown formatting, preamble, or English prose.\n"
    "2. Keep every supplied glossary term exactly as written.\n"
    "3. Keep the output length close to the draft (length ratio between 0.70 and 1.40).\n"
    "4. Do not add or remove information. Do not summarize."
)

_SECURITY_ERROR_MARKERS = (
    "server mode",
    "blocked",
    "allowlist",
    "allowed",
    "ssrf",
    "not permitted",
    "loopback",
    "localhost",
    "private",
    "customer-supplied",
    "custom provider",
    "unapproved",
)

_APPROVED_SERVER_PROVIDERS = (
    OpenAIProvider,
    GeminiProvider,
    AnthropicProvider,
    DeepSeekProvider,
)


def _is_security_provider_error(exc: Exception) -> bool:
    if isinstance(exc, (TenantIsolationError, PermissionError)):
        return True
    if isinstance(exc, AIProviderError):
        msg = str(exc).lower()
        return any(m in msg for m in _SECURITY_ERROR_MARKERS)
    return False


def _validate_server_mode_provider(provider: Optional[BaseAIProvider]) -> None:
    """
    Enforces Phase 2B / Phase 3 / Phase 3.2 server-mode provider policy:
    - Blocks automatic or explicit LocalServerProvider / localhost Ollama / is_local providers.
    - Explicitly allowlists only admin-approved provider classes (OpenAIProvider,
      GeminiProvider, AnthropicProvider, DeepSeekProvider) plus exact MockAIProvider
      for offline testing.
    - Rejects arbitrary GenericOpenAICompatibleProvider instances and any unapproved
      custom provider classes or subclasses.
    - Validates any provider base_url with resolve_dns=False during initialization
      (live DNS validation, IP blocking, IP pinning, HTTPS, and no-redirect are enforced
      on every outbound request inside BaseAIProvider._execute_http_request).
    """
    if provider is None:
        raise AIProviderError(
            "Post-editing in server mode requires an admin-approved AI provider; "
            "automatic local Ollama is disabled."
        )
    if type(provider) is MockAIProvider:
        return
    if isinstance(provider, LocalServerProvider) or getattr(provider, "is_local", False):
        raise AIProviderError(
            "Local Ollama / localhost providers are blocked in server mode."
        )
    if type(provider) is GenericOpenAICompatibleProvider:
        raise AIProviderError(
            "Customer-supplied custom provider URLs are not permitted in server mode; "
            "use an admin-approved AI provider."
        )
    if type(provider) not in _APPROVED_SERVER_PROVIDERS:
        raise AIProviderError(
            f"Unapproved AI provider '{type(provider).__name__}' is not permitted in server mode; "
            "use an admin-approved AI provider."
        )
    base_url = getattr(provider, "base_url", None)
    if base_url is not None:
        validate_provider_url(base_url, server_mode=True, resolve_dns=False)


class HindiPostEditor:
    """
    Per-block LLM post-editor with strict quality guards, domain-profile isolation,
    and desktop/server execution-mode safety.
    """

    def __init__(
        self,
        provider: Optional[BaseAIProvider] = None,
        glossary_manager: Optional[GlossaryManager] = None,
        enabled: bool = False,
        domain_profile: str = HOSPITALITY_DOMAIN_PROFILE,
        max_audit_entries: int = 200,
    ):
        self.domain_profile = normalize_domain_profile(
            domain_profile, default=HOSPITALITY_DOMAIN_PROFILE
        )
        self.glossary_manager = glossary_manager or GlossaryManager(
            domain_profile=self.domain_profile
        )
        self.enabled = enabled
        self.max_audit_entries = max(10, int(max_audit_entries))
        self.audit_log: List[Dict[str, Any]] = []

        if is_server_mode():
            if provider is not None:
                _validate_server_mode_provider(provider)
                self.provider = provider
            elif enabled:
                _validate_server_mode_provider(None)
            else:
                # Never auto-instantiate localhost Ollama in server mode
                self.provider = None
        else:
            if provider is not None:
                self.provider = provider
            else:
                # Local Ollama on localhost:11434 with qwen2.5:3b-instruct by default (Desktop Mode)
                self.provider = LocalServerProvider(
                    base_url="http://localhost:11434/v1",
                    model_name="qwen2.5:3b-instruct",
                )

    def _get_system_instructions(self) -> Tuple[str, str]:
        if self.domain_profile == HOSPITALITY_DOMAIN_PROFILE:
            return EXACT_SYSTEM_INSTRUCTION, RETRY_SYSTEM_INSTRUCTION
        return GENERAL_SYSTEM_INSTRUCTION, GENERAL_RETRY_SYSTEM_INSTRUCTION

    def _record_audit(
        self,
        *,
        page_number: int,
        block_type: str,
        status: str,
        reason: str,
        en_source: str,
        hi_draft: str,
        final_text: str,
    ) -> None:
        if is_server_mode():
            # Metadata-only in server mode (no raw customer text retained in RAM)
            entry: Dict[str, Any] = {
                "page": page_number,
                "block_type": block_type,
                "status": status,
                "reason": reason,
                "source_chars": len(en_source),
                "draft_chars": len(hi_draft),
                "candidate_chars": len(final_text),
            }
        else:
            entry = {
                "page": page_number,
                "block_type": block_type,
                "status": status,
                "reason": reason,
                "source": en_source,
                "draft": hi_draft,
                "candidate": final_text,
            }
        self.audit_log.append(entry)
        if len(self.audit_log) > self.max_audit_entries:
            del self.audit_log[: len(self.audit_log) - self.max_audit_entries]

    def apply_editorial_rules(self, en_source: str, hi_text: str) -> str:
        """
        Applies deterministic editorial rules scoped to `self.domain_profile`:
        - General Hindi rules: nukta consistency, visarga colon normalization, comma shift cleanup.
        - Hospitality-only rules (opt-in): visitor/guest distinction, hotel room terms,
          hospitality oblique forms, and hospitality literal-translation cleanups.
        """
        if not hi_text:
            return hi_text
        res = hi_text

        # 0. Deterministic pre-editor rules scoped by domain_profile
        res = apply_pre_editor_hindi_rules(
            en_source, res, target_lang="hin", domain_profile=self.domain_profile
        )

        # 1. General Hindi nukta consistency
        res = re.sub(rf"{DEV_LB}आवाज{DEV_RB}", "आवाज़", res)
        res = re.sub(rf"{DEV_LB}ज्यादा{DEV_RB}", "ज़्यादा", res)
        res = re.sub(rf"{DEV_LB}फोन{DEV_RB}", "फ़ोन", res)

        # 2. General Hindi visarga colon normalization
        res = normalize_visarga_colon(en_source, res, target_lang="hin")

        # 3. Clean comma shifts before postpositions (e.g. '..., में' -> '... में')
        res = re.sub(rf",\s*(में|को|से|पर|के|का|की|ने|तक|लिए|लिये){DEV_RB}", r" \1", res)

        if self.domain_profile != HOSPITALITY_DOMAIN_PROFILE:
            return res

        # 4. Hospitality-only visitor and guest distinction
        has_visitor = bool(re.search(r"\bvisitors?\b", en_source, re.IGNORECASE))
        has_guest = bool(re.search(r"\bguests?\b", en_source, re.IGNORECASE))

        if has_visitor and not has_guest:
            res = re.sub(r"\bमेहमानों\b", "आगंतुकों", res)
            res = re.sub(r"\bमेहमान\b", "आगंतुक", res)
            res = re.sub(r"\bअतिथियों\b", "आगंतुकों", res)
            res = re.sub(r"\bअतिथि\b", "आगंतुक", res)
        elif has_guest and not has_visitor:
            res = re.sub(r"\bमेहमानों\b", "अतिथियों", res)
            res = re.sub(r"\bमेहमान\b", "अतिथि", res)
            res = re.sub(r"\bआगंतुकों\b", "अतिथियों", res)
            res = re.sub(r"\bआगंतुक\b", "अतिथि", res)

        if "कमरे" in res or "कक्ष" in res or "होटल" in res:
            res = re.sub(r"\bयात्रियों\b", "अतिथियों", res)
            res = re.sub(r"\bयात्री\b", "अतिथि", res)

        # 5. Hospitality oblique forms before postpositions
        postpos_pat = rf"\s*(?:से|में|को|के|का|की|पर|ने|तक|पे|लिए|लिये){DEV_RB}"
        res = re.sub(rf"होटल में ठहरा हुआ अतिथि({postpos_pat})", r"होटल में ठहरे हुए अतिथि\1", res)
        res = re.sub(rf"दरवाज़े का हैंडल({postpos_pat})", r"दरवाज़े के हैंडल\1", res)
        res = re.sub(rf"मास्टर खाता({postpos_pat})", r"मास्टर खाते\1", res)

        # 6. Hospitality literal-corruption cleanups
        res = re.sub(r"सामने क[ाेी] कार्यालय", "फ्रंट ऑफिस", res)
        res = res.replace("सामने की मेज", "फ्रंट डेस्क")
        res = re.sub(r"दरवाजे की नोक|दरवाज़े की नोक|दरवाज़े का हैंडल पर|दरवाजे का हैंडल पर", "दरवाज़े के हैंडल पर", res)
        res = re.sub(r"दरवाजे की नोक|दरवाज़े की नोक", "दरवाज़े का हैंडल", res)
        res = re.sub(r"घर में रहने वाल[ेा]", "होटल में ठहरे हुए अतिथि", res)
        res = re.sub(r"घर क[ाे] टेलीफोन", "हाउस फ़ोन", res)
        return res

    def find_glossary_terms_in_block(self, en_text: str) -> Dict[str, str]:
        """Finds all glossary terms present in the source text for the active domain profile."""
        glossary = self.glossary_manager.get_glossary(
            "eng", "hin", domain_profile=self.domain_profile
        )
        matched = {}
        for en_term, val in glossary.items():
            hi_val = val.get("hindi") if isinstance(val, dict) else str(val)
            pattern = r"(?<!\w)" + re.escape(en_term) + r"(?!\w)"
            if re.search(pattern, en_text, re.IGNORECASE):
                matched[en_term] = hi_val
        return matched

    def _call_provider(self, system_instruction: str, user_content: str) -> str:
        """Helper to invoke AI provider with given system prompt."""
        if is_server_mode():
            _validate_server_mode_provider(self.provider)
        elif self.provider is None:
            raise AIProviderError("No AI provider configured for post-editing.")

        is_cloud = not getattr(self.provider, "is_local", True)
        placeholder_map: Dict[str, str] = {}
        payload_content = user_content
        if is_cloud:
            payload_content, placeholder_map = redact_sensitive_data(payload_content)

        if hasattr(self.provider, "_execute_http_request") and hasattr(self.provider, "base_url"):
            endpoint = f"{self.provider.base_url.rstrip('/')}/chat/completions"
            payload = {
                "model": self.provider.model_name,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": payload_content},
                ],
                "temperature": 0.2,
                "options": {
                    "num_ctx": 2048,
                },
            }
            headers = {"Content-Type": "application/json"}
            if self.provider.api_key:
                headers["Authorization"] = f"Bearer {self.provider.api_key}"
            data = self.provider._execute_http_request(endpoint, payload, headers)
            raw_candidate = data["choices"][0]["message"]["content"].strip()
        elif isinstance(self.provider, MockAIProvider):
            raw_candidate = user_content.split("Machine-translated Hindi Draft:\n")[-1].split("\n\n")[0].strip()
        else:
            raw_candidate = self.provider.enhance(
                text=payload_content,
                user_instructions=system_instruction,
            )

        if is_cloud and placeholder_map:
            raw_candidate = restore_sensitive_data(raw_candidate, placeholder_map)

        candidate = re.sub(r"^```(?:hindi|devanagari)?\s*", "", raw_candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate).strip()
        if candidate.startswith('"') and candidate.endswith('"'):
            candidate = candidate[1:-1].strip()
        return candidate

    def _validate_candidate(
        self,
        candidate: str,
        hi_draft: str,
        en_source: str,
        matched_glossary: Dict[str, str],
        page_number: int = 1,
    ) -> Tuple[bool, str]:
        """Validates candidate against quality guards, length, language, glossary, and numbers."""
        draft_len = max(1, len(hi_draft))
        cand_len = len(candidate)
        ratio = cand_len / draft_len
        if ratio < 0.70 or ratio > 1.40:
            return False, f"rejected_length_ratio_{ratio:.2f}"

        latin_chars = len(re.findall(r"[a-zA-Z]", candidate))
        if latin_chars > 15 and (latin_chars / max(1, cand_len)) > 0.08:
            return False, "rejected_english_prose_detected"

        # Quality Guard 1: Sentence count changed
        draft_sents = split_into_sentences(hi_draft)
        cand_sents = split_into_sentences(candidate)
        if len(cand_sents) != len(draft_sents):
            return False, f"rejected_sentence_count_mismatch_{len(cand_sents)}_vs_{len(draft_sents)}"

        # Quality Guard 2: Known bad forms
        for bad_form in KNOWN_BAD_FORMS:
            if bad_form in candidate and bad_form not in hi_draft:
                return False, f"rejected_bad_form_{bad_form}"

        # Quality Guard 3: Singular <-> Plural shift
        for sing, plur in SINGULAR_PLURAL_PAIRS:
            sing_pat = rf"(?<![\u0900-\u097F\w]){re.escape(sing)}(?![\u0900-\u097F\w])"
            plur_pat = rf"(?<![\u0900-\u097F\w]){re.escape(plur)}(?![\u0900-\u097F\w])"
            s_draft = len(re.findall(sing_pat, hi_draft))
            p_draft = len(re.findall(plur_pat, hi_draft))
            s_cand = len(re.findall(sing_pat, candidate))
            p_cand = len(re.findall(plur_pat, candidate))
            if s_draft > 0 and p_draft == 0 and p_cand > 0 and s_cand < s_draft:
                return False, f"rejected_singular_to_plural_shift_{sing}_{plur}"
            if p_draft > 0 and s_draft == 0 and s_cand > 0 and p_cand < p_draft:
                return False, f"rejected_plural_to_singular_shift_{plur}_{sing}"

        # Quality Guard 4: Dropped pronouns / subject
        for p in CRITICAL_PRONOUNS:
            p_pat = rf"(?<![\u0900-\u097F\w]){re.escape(p)}(?![\u0900-\u097F\w])"
            count_draft = len(re.findall(p_pat, hi_draft))
            count_cand = len(re.findall(p_pat, candidate))
            if count_cand < count_draft:
                return False, f"rejected_dropped_pronoun_{p}"

        # Quality Guard 5: Glossary terms preservation
        for en_t, hi_t in matched_glossary.items():
            core_hi = re.sub(r"\(.*?\)", "", hi_t).strip()
            if core_hi in hi_draft and core_hi not in candidate:
                oblique_hi = re.sub(r"ा$", "े", core_hi)
                if oblique_hi not in candidate:
                    return False, f"rejected_dropped_glossary_term_{core_hi}"

        # Quality Guard 6: Numbers preservation
        src_nums = re.findall(r"\b\d+(?:\.\d+)*\b", en_source)
        for num in src_nums:
            if num in hi_draft and num not in candidate:
                dev_num = "".join({"0":"०","1":"१","2":"२","3":"३","4":"४","5":"५","6":"६","7":"७","8":"८","9":"९"}.get(c, c) for c in num)
                if dev_num not in candidate:
                    return False, f"rejected_number_altered_{num}"

        # Quality Guard 8: Postpositional phrase preservation (e.g. "दृश्य रूप से" -> "दृश्य से")
        postpos_phrase_patterns = [
            rf"{DEV_LB}([\u0900-\u0963\u0970-\u097F]+)\s+रूप\s+से{DEV_RB}",
            rf"{DEV_LB}([\u0900-\u0963\u0970-\u097F]+)\s+तरह\s+से{DEV_RB}",
            rf"{DEV_LB}([\u0900-\u0963\u0970-\u097F]+)\s+तौर\s+पर{DEV_RB}",
        ]
        for pat in postpos_phrase_patterns:
            for m in re.finditer(pat, hi_draft):
                full_phrase = m.group(0)
                leading_word = m.group(1)
                corrupt_form = rf"{DEV_LB}{re.escape(leading_word)}\s+(?:से|पर){DEV_RB}"
                if re.search(corrupt_form, candidate) and full_phrase not in candidate:
                    return False, f"rejected_postpositional_phrase_corrupted_{leading_word}_से"

        # Quality Guard 9: Local repeated content word within 5 words
        IGNORE_REPETITION_WORDS = {
            "है", "हैं", "था", "थी", "थे", "का", "के", "की", "में", "से", "को", "पर", "और", "या", "ने", "तो", "भी", "ही"
        }
        cand_word_list = re.findall(r"[\u0900-\u0963\u0970-\u097F]+", candidate)
        for i, w in enumerate(cand_word_list):
            if len(w) < 3 or w in IGNORE_REPETITION_WORDS:
                continue
            for j in range(i + 1, min(i + 6, len(cand_word_list))):
                if cand_word_list[j] == w:
                    draft_word_list = re.findall(r"[\u0900-\u0963\u0970-\u097F]+", hi_draft)
                    was_in_draft = False
                    for di, dw in enumerate(draft_word_list):
                        if dw == w:
                            for dj in range(di + 1, min(di + 6, len(draft_word_list))):
                                if draft_word_list[dj] == w:
                                    was_in_draft = True
                                    break
                        if was_in_draft:
                            break
                    if not was_in_draft:
                        return False, f"rejected_new_local_repeated_word_{w}"

        # Quality Guard 10: Change ratio limit (reject if > 15% words changed vs clean draft)
        draft_tokens = re.findall(r"[\u0900-\u0963\u0970-\u097F\w]+", hi_draft)
        cand_tokens = re.findall(r"[\u0900-\u0963\u0970-\u097F\w]+", candidate)
        if draft_tokens:
            import difflib
            matcher = difflib.SequenceMatcher(None, draft_tokens, cand_tokens)
            matching_tokens = sum(size for _, _, size in matcher.get_matching_blocks())
            changed_words = max(len(draft_tokens) - matching_tokens, len(cand_tokens) - matching_tokens)
            change_ratio = changed_words / len(draft_tokens)
            if change_ratio > 0.15:
                from translation.quality_checker import check_hindi_quality
                q_rep = check_hindi_quality(
                    en_source,
                    hi_draft,
                    page_number=page_number,
                    auto_log_flags=False,
                    target_lang="hin",
                    domain_profile=self.domain_profile,
                )
                if q_rep.is_valid:
                    return False, f"rejected_excessive_word_change_{change_ratio:.1%}"

        # Quality Guard 11: Ungrounded / hallucinated content words added by LLM
        draft_words = set(re.findall(r"[\u0900-\u097F]+", hi_draft))
        cand_words = re.findall(r"[\u0900-\u097F]+", candidate)
        for cw in cand_words:
            if len(cw) >= 4 and cw not in draft_words and cw not in STOPWORDS_DEV:
                glossary_match = any(cw in g_hi for g_hi in matched_glossary.values())
                if not glossary_match:
                    base_cw = cw.replace("़", "")
                    if not any(base_cw in dw.replace("़", "") for dw in draft_words):
                        return False, f"rejected_hallucinated_word_{cw}"

        return True, "accepted"

    def _post_edit_single_chunk(
        self,
        en_source: str,
        hi_draft: str,
        block_type: str = "paragraph",
        page_number: int = 1,
    ) -> Tuple[str, bool, str]:
        """Processes a single <= 400 char sentence group with validation and retry."""
        matched_glossary = self.find_glossary_terms_in_block(en_source)

        glossary_str = ""
        if matched_glossary:
            glossary_lines = [f"- {en}: {hi}" for en, hi in matched_glossary.items()]
            glossary_str = "Supplied Glossary Terms (Must NOT be changed):\n" + "\n".join(glossary_lines) + "\n\n"

        user_content = (
            f"English Source:\n{en_source}\n\n"
            f"Machine-translated Hindi Draft:\n{hi_draft}\n\n"
            f"{glossary_str}"
            "Corrected Hindi paragraph:"
        )

        sys_prompt, retry_prompt = self._get_system_instructions()

        try:
            # Attempt 1: Normal instruction
            cand1 = self._call_provider(sys_prompt, user_content)
            is_valid, reason = self._validate_candidate(cand1, hi_draft, en_source, matched_glossary, page_number=page_number)
            if is_valid:
                cand1 = self.apply_editorial_rules(en_source, cand1)
                return cand1, True, "accepted"

            # Attempt 2: Stricter retry prompt before fallback
            cand2 = self._call_provider(retry_prompt, user_content)
            is_valid2, reason2 = self._validate_candidate(cand2, hi_draft, en_source, matched_glossary, page_number=page_number)
            if is_valid2:
                cand2 = self.apply_editorial_rules(en_source, cand2)
                return cand2, True, "accepted_after_retry"

            # Both attempts rejected -> fall back to polished draft
            fallback_txt = self.apply_editorial_rules(en_source, hi_draft)
            return fallback_txt, False, reason2

        except (TenantIsolationError, PermissionError):
            raise
        except Exception as e:
            if is_server_mode() and _is_security_provider_error(e):
                raise
            fallback_txt = self.apply_editorial_rules(en_source, hi_draft)
            return fallback_txt, False, f"fallback_draft_error_{type(e).__name__}_{e}"

    def post_edit_block(
        self,
        en_source: str,
        hi_draft: str,
        block_type: str = "paragraph",
        page_number: int = 1,
    ) -> Tuple[str, bool, str]:
        """
        Runs LLM post-editing on a block.
        If block > 400 chars, splits into sentence groups before sending.
        Returns: (final_text, was_edited, reason_or_status)
        """
        if not self.enabled or not hi_draft.strip() or not en_source.strip():
            return hi_draft, False, "skipped_empty_or_disabled"

        if is_server_mode():
            _validate_server_mode_provider(self.provider)

        # Apply deterministic rules scoped to domain_profile on draft before chunking or editing
        hi_draft = apply_pre_editor_hindi_rules(
            en_source, hi_draft, page_number=page_number, target_lang="hin", domain_profile=self.domain_profile
        )

        # For non-prose structured lines (TOC lines, MCQ options, labels) or headers,
        # apply deterministic editorial rules directly to preserve structure and avoid hallucination.
        if block_type in ("toc_line", "side_box_label", "mcq_option", "header", "page_number"):
            fallback_txt = self.apply_editorial_rules(en_source, hi_draft)
            return fallback_txt, False, "skipped_structured_line"

        # Split blocks longer than 400 characters into sentence groups
        if len(hi_draft) > 400:
            hi_sents = split_into_sentences(hi_draft)
            en_sents = split_into_sentences(en_source)
            if len(hi_sents) > 1 and len(en_sents) > 1:
                groups = []
                curr_hi = []
                curr_en = []
                curr_len = 0
                total_en = len(en_sents)
                total_hi = len(hi_sents)

                for idx, h_s in enumerate(hi_sents):
                    en_idx = min(int(idx * (total_en / total_hi)), total_en - 1)
                    e_s = en_sents[en_idx]
                    if curr_hi and (curr_len + len(h_s) > 350 or len(curr_hi) >= 3):
                        groups.append((" ".join(curr_en), " ".join(curr_hi)))
                        curr_hi = [h_s]
                        curr_en = [e_s]
                        curr_len = len(h_s)
                    else:
                        curr_hi.append(h_s)
                        if e_s not in curr_en:
                            curr_en.append(e_s)
                        curr_len += len(h_s)
                if curr_hi:
                    groups.append((" ".join(curr_en), " ".join(curr_hi)))

                edited_parts = []
                any_edited = False
                reasons = []
                for g_en, g_hi in groups:
                    ed_txt, was_ed, r_stat = self._post_edit_single_chunk(g_en, g_hi, block_type, page_number)
                    edited_parts.append(ed_txt)
                    reasons.append(r_stat)
                    if was_ed:
                        any_edited = True

                final_text = " ".join(edited_parts)
                status = "accepted" if any_edited else "rejected"
                summary_reason = "chunked_edit_accepted" if any_edited else f"chunked_rejected_{','.join(reasons)}"
                self._record_audit(
                    page_number=page_number,
                    block_type=block_type,
                    status=status,
                    reason=summary_reason,
                    en_source=en_source,
                    hi_draft=hi_draft,
                    final_text=final_text,
                )
                return final_text, any_edited, status

        # Single block <= 400 characters
        final_text, was_edited, reason = self._post_edit_single_chunk(
            en_source, hi_draft, block_type=block_type, page_number=page_number
        )
        status = "accepted" if was_edited else "rejected"
        self._record_audit(
            page_number=page_number,
            block_type=block_type,
            status=status,
            reason=reason,
            en_source=en_source,
            hi_draft=hi_draft,
            final_text=final_text,
        )
        return final_text, was_edited, reason

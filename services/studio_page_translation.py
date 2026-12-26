"""One-click translation of a page, or of words that the editor selects on it, with the translation model on this server."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

from services.book_quality_state import holds_only_source_text, is_untranslated
from services.runtime_incident_store import record_runtime_incident

MAX_SELECTION = 600
_COMPONENT_DIR = Path(__file__).resolve().parent.parent / "assets" / "select_words"
_BUSY = "The translation model is working on a book or another page. Please try again in a few minutes."


def needs_translation(page: Dict[str, Any], source_lang: str, target_lang: str) -> bool:
    return is_untranslated(page) or holds_only_source_text(page, source_lang, target_lang)


def translate_selection(
    text: str, start: int, selected: str, *, source_lang: str, target_lang: str, tenant_id: str, translator: Any = None
) -> str:
    """
    `text` with the `selected` words, which begin at `start`, replaced by their translation. Raises ValueError with a
    message for the editor when that is not possible.
    """
    words = selected.strip()
    start += len(selected) - len(selected.lstrip())
    if not any(ch.isalpha() for ch in words):
        raise ValueError("Please select at least one word.")
    if len(words) > MAX_SELECTION:
        raise ValueError(f"Please select at most {MAX_SELECTION} characters, or translate the whole page.")
    if text[start : start + len(words)] != words:
        raise ValueError("The text has changed since you selected the words. Please select them again.")

    from services.thread_manager import INDICTRANS2_LOCK, indictrans2_inference_slot
    from translation.translator_factory import get_translator

    engine = translator or get_translator("indictrans2")
    if not engine.is_available() or not engine.is_pair_supported(source_lang, target_lang):
        raise ValueError("The translation model for these languages is not installed on this server.")
    if INDICTRANS2_LOCK.locked():
        raise ValueError(_BUSY)
    with indictrans2_inference_slot(job_id="studio-selection", tenant_id=tenant_id):
        result = engine.translate(" ".join(words.split()), source_lang, target_lang).translated_text.strip()
    # The model ends every answer like a sentence.
    if words[-1] not in ".?!।۔":
        result = result.rstrip(" .।۔")
    if not result or result.casefold() == words.casefold():
        raise ValueError("The model gave no translation for these words. They were not changed.")
    return text[:start] + result + text[start + len(words) :]


def render_page_translation(
    st: Any,
    *,
    page: Dict[str, Any],
    text: str,
    source_lang: str,
    target_lang: str,
    tenant_id: str,
    key: str,
    job_active: bool,
    translate_page: Callable[[], None],
    save_text: Callable[[str], None],
) -> None:
    """The two buttons. `translate_page` starts the job for the page, `save_text` stores the page's new text."""
    if source_lang == target_lang:
        return
    number = page["page_number"]
    st.markdown("**🌐 Translate on this server (free)**")
    if page.get("is_human_locked"):
        st.caption(f"Page {number} is locked, so it cannot be translated again.")
        return
    if needs_translation(page, source_lang, target_lang):
        st.warning(f"Page {number} is not translated yet.")
        if st.button(
            f"🌐 Translate Page {number}",
            type="primary",
            width="stretch",
            disabled=job_active,
            key=f"translate_page_{key}",
            help="Uses the translation model on this server. The result is a draft that an editor must correct.",
        ):
            translate_page()
    with st.expander("Translate selected words"):
        st.caption("Select words with the mouse, then press the button below them.")
        last, problem = f"_translated_selection_{key}", f"_selection_problem_{key}"
        chosen = _select_words(
            text=text,
            rtl=target_lang in ("urd", "ara"),
            answered=st.session_state.get(last, ""),
            key=f"select_words_{key}",
            default=None,
        )
        if problem in st.session_state:
            st.warning(st.session_state.pop(problem))
        if chosen and st.session_state.get(last) != chosen["id"]:
            st.session_state[last] = chosen["id"]
            new_text: Optional[str] = None
            with st.spinner("Translating the selected words..."):
                try:
                    new_text = translate_selection(
                        text,
                        int(chosen["start"]),
                        str(chosen["text"]),
                        source_lang=source_lang,
                        target_lang=target_lang,
                        tenant_id=tenant_id,
                    )
                except ValueError as exc:
                    st.session_state[problem] = str(exc)
                except Exception as exc:
                    record_runtime_incident(
                        "services.studio_page_translation", "translate_selection", exc, context=target_lang, severity="error"
                    )
                    st.session_state[problem] = "The translation model stopped with an error. The text was not changed."
            if new_text is not None:
                save_text(new_text)
            st.rerun()


def _select_words(**args: Any) -> Optional[Dict[str, Any]]:
    import streamlit.components.v1 as components

    return components.declare_component("select_words", path=str(_COMPONENT_DIR))(**args)

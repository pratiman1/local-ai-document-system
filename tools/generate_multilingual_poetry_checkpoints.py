"""
tools/generate_multilingual_poetry_checkpoints.py
-------------------------------------------------
Translates the 11-page Poetry document block-by-block into Malayalam (mal)
and Tamil (tam) using AI4Bharat IndicTrans2 (100% offline).
High-speed batched generation on CPU with:
- batch_size = 8
- num_beams = 2
- Real-time flush logging
- Untouched footers and page numbers ("3 • A Little Book of Poetry Stories & Poems")
- Block boundaries, rectangles, and fonts
- Poem stanza line breaks
- Decorative titles
"""

import sys
import json
import time
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from translation.indictrans2_translator import IndicTrans2Translator
from translation.indictrans2_mapping import app_code_to_indictrans
from translation.indic_text_processor import split_into_sentences

DECORATIVE_TITLES_MAL = {
    "tweetspeak poetry": "ട്വീറ്റ്സ്പീക്ക് പൊയട്രി",
    "tweetspeak": "ട്വീറ്റ്സ്പീക്ക്",
    "poetry": "കവിത",
    "fell in love": "പ്രണയത്തിലായി",
    "she gave me": "അവൾ എനിക്ക് തന്നു",
    "fill the heart": "ഹൃദയം നിറയ്ക്കുക",
    "ink & tears": "മഷിയും കണ്ണീരും",
    "curtain time": "തിരശ്ശീല സമയം",
    "poems like air": "കാറ്റുപോലുള്ള കവിതകൾ",
    "heartbeat": "ഹൃദയമിടിപ്പ്",
    "bloom & nest": "വിടരലും കൂടും",
    "poetry in bloom": "വിടരുന്ന കവിത",
    "affiance of poetry": "കവിതയുടെ വാഗ്ദാനം",
    "inviting me out": "എന്നെ പുറത്തേക്ക് ക്ഷണിക്കുന്നു",
    "belonging": "സ്വന്തം",
}

DECORATIVE_TITLES_TAM = {
    "tweetspeak poetry": "ட்வீட்ஸ்பீக் கவிதை",
    "tweetspeak": "ட்வீட்ஸ்பீக்",
    "poetry": "கவிதை",
    "fell in love": "காதலில் விழுந்தேன்",
    "she gave me": "அவள் எனக்குக் கொடுத்தாள்",
    "fill the heart": "இதயத்தை நிரப்புங்கள்",
    "ink & tears": "மை மற்றும் கண்ணீர்",
    "curtain time": "திரை நேரம்",
    "poems like air": "காற்று போன்ற கவிதைகள்",
    "heartbeat": "இதயத்துடிப்பு",
    "bloom & nest": "மலர்தலும் கூடும்",
    "poetry in bloom": "மலரும் கவிதை",
    "affiance of poetry": "கவிதையின் பிணைப்பு",
    "inviting me out": "என்னை வெளியே அழைக்கிறது",
    "belonging": "சொந்தம்",
}


def split_stanza_into_lines(translated_text: str, target_line_count: int) -> str:
    """Splits translated text into roughly equal lines matching original line count."""
    if target_line_count <= 1:
        return translated_text.strip()

    words = translated_text.strip().split()
    if len(words) < target_line_count:
        return translated_text.strip()

    words_per_line = max(1, len(words) // target_line_count)
    lines = []
    current_line = []

    for i, w in enumerate(words):
        current_line.append(w)
        if len(lines) < target_line_count - 1 and len(current_line) >= words_per_line:
            lines.append(" ".join(current_line))
            current_line = []

    if current_line:
        if len(lines) < target_line_count:
            lines.append(" ".join(current_line))
        else:
            lines[-1] = lines[-1] + " " + " ".join(current_line)

    return "\n".join(lines)


class BatchedTranslator:
    def __init__(self):
        self.translator = IndicTrans2Translator()
        self.translator._load_model_for_direction("en-indic")
        self.model = self.translator._model
        self.tokenizer = self.translator._tokenizer
        self.ip = self.translator._ip
        self.src_flores = "eng_Latn"

    def translate_sentences(self, sentences: list, tgt_lang: str) -> list:
        if not sentences:
            return []
        tgt_flores = app_code_to_indictrans(tgt_lang)
        batch_size = 8
        results = []

        for i in range(0, len(sentences), batch_size):
            chunk = sentences[i : i + batch_size]
            batch = self.ip.preprocess_batch(chunk, src_lang=self.src_flores, tgt_lang=tgt_flores)
            inputs = self.tokenizer(
                batch,
                src_lang=self.src_flores,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            inputs = {k: v.to(device="cpu") for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    use_cache=True,
                    min_length=0,
                    max_length=256,
                    num_beams=2,
                    num_return_sequences=1,
                )
            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            translated = self.ip.postprocess_batch(decoded, lang=tgt_flores)
            results.extend(translated)

        return results


def generate_checkpoints():
    src_ckpt_path = PROJECT_ROOT / "exports" / "poetry_11p_block_checkpoint.json"
    with open(src_ckpt_path, "r", encoding="utf-8") as f:
        src_data = json.load(f)

    print("Initializing BatchedTranslator...", flush=True)
    bt = BatchedTranslator()
    print("✓ Model and tokenizer loaded successfully.", flush=True)

    for tgt_lang, title_map, lang_name in [
        ("mal", DECORATIVE_TITLES_MAL, "Malayalam"),
        ("tam", DECORATIVE_TITLES_TAM, "Tamil"),
    ]:
        t0 = time.time()
        print(f"\n=======================================================", flush=True)
        print(f"Translating 11-page Poetry document to {lang_name} ({tgt_lang})...", flush=True)
        print(f"=======================================================", flush=True)

        tgt_pages = {}
        for p_num_str in sorted(src_data["pages"].keys(), key=int):
            p_t0 = time.time()
            p_data = src_data["pages"][p_num_str]
            p_num = int(p_num_str)

            # 1. Collect all translatable blocks and map sentences
            translatable_items = []  # (block_idx, orig_text, block_type, line_count)
            tgt_blocks = []

            for bi, b in enumerate(p_data["blocks"]):
                b_copy = dict(b)
                b_type = b.get("block_type")
                orig_text = b.get("original_text", "")
                orig_lines = b.get("original_lines", [])
                line_count = b.get("line_count", len(orig_lines))

                # 1. FOOTER: Untouched
                if b_type == "FOOTER":
                    b_copy["translated_text"] = orig_text
                    tgt_blocks.append((bi, b_copy, None))

                # 2. WEBSITE: Untouched
                elif b_type == "WEBSITE":
                    b_copy["translated_text"] = orig_text
                    tgt_blocks.append((bi, b_copy, None))

                # 3. TITLE: Use title map or translate
                elif b_type == "TITLE":
                    raw_title = orig_text.lower().strip()
                    title_trans = ""
                    for k, v in title_map.items():
                        if k in raw_title:
                            title_trans = v
                            break
                    if title_trans:
                        b_copy["translated_text"] = title_trans
                        tgt_blocks.append((bi, b_copy, None))
                    else:
                        tgt_blocks.append((bi, b_copy, "TITLE"))
                        translatable_items.append((bi, orig_text, "TITLE", line_count))

                # 4. POEM_STANZA
                elif b_type == "POEM_STANZA":
                    tgt_blocks.append((bi, b_copy, "POEM_STANZA"))
                    translatable_items.append((bi, orig_text, "POEM_STANZA", line_count))

                # 5. PROSE / HEADING / BYLINE
                else:
                    tgt_blocks.append((bi, b_copy, "PROSE"))
                    translatable_items.append((bi, orig_text, "PROSE", line_count))

            # Batch translate all translatable texts on this page
            if translatable_items:
                # Prepare sentences
                item_sentence_maps = []
                all_sentences = []
                for bi, text, b_type, l_count in translatable_items:
                    s_list = split_into_sentences(text)
                    if not s_list:
                        s_list = [text.strip()] if text.strip() else [text]
                    item_sentence_maps.append((bi, len(all_sentences), len(s_list), b_type, l_count))
                    all_sentences.extend(s_list)

                # Run fast batched translation
                all_trans = bt.translate_sentences(all_sentences, tgt_lang)

                # Reassemble blocks
                trans_by_block = {}
                for bi, start_idx, count, b_type, l_count in item_sentence_maps:
                    slice_trans = all_trans[start_idx : start_idx + count]
                    full_text = " ".join(slice_trans)
                    if b_type == "POEM_STANZA":
                        full_text = split_stanza_into_lines(full_text, l_count)
                    trans_by_block[bi] = full_text

                # Update blocks
                final_blocks = []
                for bi, b_copy, need_trans in tgt_blocks:
                    if need_trans and bi in trans_by_block:
                        b_copy["translated_text"] = trans_by_block[bi]
                    final_blocks.append(b_copy)
            else:
                final_blocks = [b_copy for bi, b_copy, _ in tgt_blocks]

            tgt_pages[p_num_str] = {
                "page_number": p_num,
                "blocks": final_blocks,
            }
            p_elapsed = time.time() - p_t0
            print(f"Page {p_num:2d}/11 translated ({len(translatable_items)} blocks, {p_elapsed:.1f}s)", flush=True)

        out_ckpt_path = PROJECT_ROOT / "exports" / f"poetry_11p_{tgt_lang}_block_checkpoint.json"
        with open(out_ckpt_path, "w", encoding="utf-8") as f:
            json.dump({"pages": tgt_pages}, f, indent=2, ensure_ascii=False)
        total_elapsed = time.time() - t_start
        print(f"✓ Saved {lang_name} block checkpoint ({total_elapsed:.1f}s) to: {out_ckpt_path.name}\n", flush=True)


if __name__ == "__main__":
    t_start = time.time()
    generate_checkpoints()
    print(f"All multilingual checkpoints generated in {time.time() - t_start:.1f}s!", flush=True)

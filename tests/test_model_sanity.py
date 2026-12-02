"""
tests/test_model_sanity.py
--------------------------
Direct sanity test of qwen2.5:3b-instruct via local Ollama against 5 specified test sentences.
"""

import time
import json
import urllib.request
import re

SYSTEM_PROMPT = (
    "You are a professional Hindi editor for a hotel management textbook. "
    "You get the English source and a machine-translated Hindi draft. "
    "Fix grammar, sentence flow, postpositions, agreement, and nukta usage. "
    "Do not change any term from the supplied glossary. "
    "Use आगंतुक for visitor and अतिथि for guest. "
    "Keep sentences short and natural, as in a Hindi textbook, and avoid heavy Sanskritized words where a common word exists. "
    "Do not add or remove information. Do not summarize. "
    "Return only the corrected Hindi paragraph."
)

test_cases = [
    {
        "id": 1,
        "source": "There are only two methods for an in-house guest to be contacted:",
        "draft": "एक होटल में ठहरा हुआ अतिथि से संपर्क करने के लिए केवल दो तरीके हैंः",
        "glossary": {"in-house guest": "होटल में ठहरा हुआ अतिथि"}
    },
    {
        "id": 2,
        "source": "Before hanging up, it is important to read the message back to the person who called and make sure they understand it.",
        "draft": "फोन रखने से पहले, संदेश को उस व्यक्ति को वापस पढ़ना महत्वपूर्ण है जिसने फोन किया है और सुनिश्चित करें कि वे इसे समझते हैं।",
        "glossary": {}
    },
    {
        "id": 3,
        "source": "The Top Copy is sent to the room and hidden under the door.",
        "draft": "शीर्ष प्रति कमरे में भेजी जाती है और दरवाजे के नीचे छिपी होती है।",
        "glossary": {}
    },
    {
        "id": 4,
        "source": "The Second Copy is put in the right place, outside of the Mail and Key Rack's pigeon hole.",
        "draft": "दूसरी प्रति को मेल और की रैक के कबूतर के छेद के बाहर सही जगह पर रखा जाता है।",
        "glossary": {"Mail and Key Rack": "मेल और चाबी रैक", "pigeon hole": "पिजन होल"}
    },
    {
        "id": 5,
        "source": "Front Office is critical.",
        "draft": "फ्रंट ऑफिस महत्वपूर्ण है।",
        "glossary": {"Front Office": "फ्रंट ऑफिस"}
    }
]

def run_sanity_tests():
    print("=== SANITY TEST RESULTS FOR qwen2.5:3b-instruct ===")
    results = []
    total_time = 0.0

    for tc in test_cases:
        glossary_str = ""
        if tc["glossary"]:
            glossary_str = "Supplied Glossary Terms (Must NOT be changed):\n" + "\n".join(f"- {k}: {v}" for k, v in tc["glossary"].items()) + "\n\n"
        
        user_prompt = (
            f"English Source:\n{tc['source']}\n\n"
            f"Machine-translated Hindi Draft:\n{tc['draft']}\n\n"
            f"{glossary_str}"
            "Corrected Hindi paragraph:"
        )
        
        payload = {
            "model": "qwen2.5:3b-instruct",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.2,
            "options": {
                "num_ctx": 2048
            }
        }
        
        req = urllib.request.Request(
            "http://localhost:11434/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_out = data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            raw_out = f"ERROR: {e}"
        dt = time.time() - t0
        total_time += dt
        
        # Clean quotes/backticks
        candidate = re.sub(r"^```(?:hindi|devanagari)?\s*", "", raw_out, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate).strip()
        if candidate.startswith('"') and candidate.endswith('"'):
            candidate = candidate[1:-1].strip()

        # Checks
        is_hindi_only = bool(re.search(r"[\u0900-\u097F]", candidate)) and not bool(re.search(r"[a-zA-Z]{3,}", candidate))
        draft_len = len(tc["draft"])
        out_len = len(candidate)
        ratio = round(out_len / max(1, draft_len), 2)
        len_ok = 0.70 <= ratio <= 1.40
        
        kept_glossary = True
        for k, v in tc["glossary"].items():
            if v not in candidate:
                kept_glossary = False
                
        results.append({
            "id": tc["id"],
            "source": tc["source"],
            "draft": tc["draft"],
            "raw_output": raw_out,
            "cleaned": candidate,
            "time_sec": round(dt, 2),
            "ratio": ratio,
            "len_ok": len_ok,
            "hindi_only": is_hindi_only,
            "glossary_kept": kept_glossary
        })
        
        print(f"\n--- Case {tc['id']} (Time: {dt:.2f}s) ---")
        print(f"Source: {tc['source']}")
        print(f"Draft : {tc['draft']}")
        print(f"Output: {candidate}")
        print(f"Length Ratio: {ratio} (OK: {len_ok})")
        print(f"Hindi Only: {is_hindi_only}")
        print(f"Glossary Kept: {kept_glossary}")

    print(f"\nAverage time per call: {total_time / len(test_cases):.2f}s")
    return results

if __name__ == "__main__":
    run_sanity_tests()

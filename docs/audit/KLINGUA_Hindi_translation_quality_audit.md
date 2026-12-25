# Fix KLINGUA's layout and gates first

**Answer first:** the 20-page draft of *Biographical Encyclopaedia of Social Workers* is **not publishable yet**. Most of the visible Hindi prose is fluent: in a block-by-block review of the 73 body blocks on pp.11–20, **38 (52%) were publishable as-is, 12 (16%) needed a light edit and 23 (32%) needed a rebuild or retranslation** (Draft pp.11–20). The biggest losses do not come mainly from the MT model. They come from the **Stage 8 "exact copy" layout rebuild**, which shrinks text to as little as 1.2 pt, drops overflow and wrecks the table of contents. They also come from **gates that run in the wrong place**: script_guard runs before Pass-2 but not after it, and the completeness check runs on segments, not on the rendered page. On top of that, the PDF's text layer is broken on **18 of 18 text pages**, so copy/paste, search, screen readers, ebook conversion and AI detectors all see garbled Hindi even where the page looks right. To reach publishing grade, KLINGUA needs four changes, in Pareto order:

1. Replace bbox overlay with a structured document model and a real typesetter.
2. Translate by entry against a locked book bible.
3. Run every gate on the final output and block export when one fails.
4. Fund a human post-editing chain under ISO 18587.

Model choice matters, but it comes fourth, and an in-house blind bake-off should settle it, not anyone's opinion. All counts below come from the 20-page sample only.

## The situation: fluent sentences, broken book

*Situation:* KLINGUA runs an eight-stage pipeline. Stage 4 is IndicTrans2 Pass-1 on an ephemeral H100. Stage 6 is a Pass-2 LLM "publisher transcreation" (default `qwen3.8-max`) on whole-page chunks of ≤3,800 characters. Stage 8, `build_universal_exact_copy`, "re-flows translated text into original bboxes" with "min font-size shrink-then-flow (never clip)" (KLINGUA architecture note). *Complication:* the draft contradicts several of the architecture's own invariants. Text is clipped, pages are silently short and script bleeds through. *Question:* how good is the draft, and what changes get it to human grade? *Answer:* the scorecard below. The model is the smallest problem on it.

| Dimension (20-page sample) | Measured result | Verdict |
|---|---|---|
| Visible body blocks, pp.11–20 (n=73) | A 38 (52%) / B 12 (16%) / C 23 (32%) | ~1 in 3 blocks needs rebuild |
| Table of contents, pp.5–9 | ~9 of 20 sections complete; sections 4, 6(i), 8, 11–13, 16–18, 20 missing or truncated | 0% usable |
| Body glyphs under 7 pt, pp.11–20 | 4,680 of 17,660 (26.5%); minimum 1.6 pt (p.19); p.12 is 76% sub-7 pt | Fails print legibility |
| TOC glyphs under 7 pt | 1,004 of 4,333 (23%); minimum 1.2 pt (p.9) | Fails |
| Mid-sentence orphans / truncations | 10, on 7 of 10 body pages | Fails "never ship a short page" |
| Foreign-script characters | 9 characters in 5 places (CJK, Hangul, Thai, Arabic, Polish) | Fails target-script purity |
| Name drift | Abbott ऐबट ×8 → एबॉट ×21; Addams ऐडम्स ×3 → एडम्स ×24, each switching exactly at a page break | Fails consistency memory |
| Text layer | 383 line-wraps with no space; ≥55 glued tokens within lines (~1.5% of 3,878 tokens, lower bound); untagged; no ActualText | 18/18 pages defective |
| Front matter | Titles on pp.1 and 3 still in English; p.4 visually acceptable; ISBN preserved | Partial |

The A/B/C split is one reviewer's judgement from rendered pages without the English source. Treat it as ±10 points. The real publish-ready share is also below 52%, because even "A" blocks inherit the broken text layer and the book-level name drift.

## Nine defect classes trace to four pipeline stages

About **70% of the severe defects trace to Stage 8**. That figure is the auditor's estimate from the defect catalogue. Script bleed and term drift trace to **Stage 6 output that no guard inspects**. True meaning errors exist, but they are the smaller share. The table is ranked by impact on publishability.

| # | Defect class | Evidence (20-page sample) | Root-cause stage | Claimed guard that did not act | Fix |
|---|---|---|---|---|---|
| 1 | **Content loss and orphan fragments** | p.12: the preface jumps from "…सामाजिक विकारों के परिणामों से" to "उदाहरण के लिए…". The sentences on social work's origins as control/reform and poverty-as-disease are missing from both the page and the content stream. p.14: Edith Abbott's heading and opening sentence are lost, so her bio reads as Grace's. Orphans on pp.16–20 ("उन्हें क्रमशः", "(यद्यपि ग्रेट") | **Stage 8** fills fixed per-block bboxes, and overflow is dropped | "never clip"; completeness gate (runs before layout) | Flow paragraphs through frames onto new pages; run the completeness gate on text extracted from the final PDF |
| 2 | **Shrunken, overlapping text** | 26.5% of body glyphs under 7 pt; body size swings from ~6 to 9.2 pt on one page; on pp.14, 16, 18, 19, 20 the header rule **strikes through** tiny body text; p.12 is ~60% blank | **Stage 8** shrink-to-fit per box with no floor; header slot reused after Stage 3 stripped the header text but kept its rule | "min font-size … never clip" | One body size and one leading for the whole book; fail the build below the floor |
| 3 | **TOC destroyed** | Sections 8, 11–13 (K–M) and 16–18 lost; "20. U …… 825" sits in the header slot above "19. T"; dot leaders split from page numbers; roman numerals "VI" vs "viii" | **Stage 2/8**: no TOC block type (only heading/paragraph/bullet/table/caption) | none | Detect TOC as a structured type; regenerate it from the typeset book, never translate it in place |
| 4 | **Broken text layer** | 383 missing line-end spaces ("जिन्होंनेविशेष", "अबसामाजिकसशक्तिकरण"); geometric extractors scramble order ("1909 मे शिकागो ं ऐबट ने…" vs the correct visible "1909 में ऐबट ने शिकागो…"); untagged PDF | **Stage 8 text-layer writer** (mechanism inferred) | none | Typesetter that emits real U+0020, logical order, tagged PDF/UA |
| 5 | **Name and term drift** | ऐबट→एबॉट at the p.13/14 break; ऐडम्स→एडम्स at p.16/17; रॉकफ़र्ड/रॉकफ़ोर्ड; अब्रामोवित्ज़/अब्रामोविट्ज़; "social worker" rendered three ways (सामाजिक कार्यकर्ता / समाजसेवक ×5 / समाज सेविका); settlement house = सेटलमेंट हाउस vs बस्ती-गृह; nukta drift गरीब ×5 vs ग़रीब ×3 | **Stage 6** page-scoped Pass-2 with the glossary not enforced afterwards | consistency_memory | Locked book bible, injected per chunk and enforced after Pass-2 |
| 6 | **Script bleed** | p.5 "阿克्सेल होनेथ" (CJK); p.8 Arabic yeh plus RTL marks; p.9 "स्टानिसław", "कूห์น" (Thai); p.20 body "उसकी 접근 इतनी…" (Korean common noun, not a name) | **Stage 6** LLM output; script_guard runs at Stage 5, before Pass-2 | script_guard (the architecture's own Known Gap, confirmed and broader than "proper names") | script_guard on every stage output, including the TOC; reject and retry |
| 7 | **Meaning and fact errors** | "Ph.M." → "पी.एम." (p.13); "पठन-पाठन" for ran/edited the *Social Service Review* (p.15); "देवर/सौतेले भाई" slash hedge, where देवर is wrong for an unmarried woman (p.18); "सर्व-संप्रदायिक" inverts "nonsectarian" (p.20); honorific वे→उसने at the p.17/18 break | **Stage 4/6**; abbreviation not masked; Stage 7 QA does not gate export | token_masker (acronyms); translation_qa_engine | Locked abbreviation table; span-level LLM proofreading; human post-edit |
| 8 | **Register / translationese** | "गैर-कल्पना पुस्तकों" (nonfiction calque), "पक्षपोषण", "भावुक सांख्यिकीविद्" beside "करियर", "लॉबिस्ट"; headings run into body text (pp.19–20) | **Stage 6** prompt and style sheet; **Stage 2** heading detection | none | House style sheet injected into every pass; editor review |
| 9 | **Front matter and running heads** | Titles on pp.1 and 3 untranslated (vector art, 0 glyphs); footer "सोशल वर्कर्स का बायोग्राफिकल एनसाइक्लोपीडिया 8" leaked into the p.19 body | **Stage 2/3/8** | header/footer stripping; diagram OCR | Regenerate running heads from chapter titles; redesign the title pages manually |

The fact errors were checked against Wikipedia, because no English source was supplied. In 1909 Grace Abbott received **"a Ph.M. in political science"** from Chicago ([Wikipedia: Grace Abbott](https://en.wikipedia.org/wiki/Grace_Abbott)). Harry Haldeman, who operated on Addams's back, was her brother-in-law, so जीजा is correct, not देवर ([Wikipedia: Jane Addams](https://en.wikipedia.org/wiki/Jane_Addams)). Abbott and Breckinridge jointly founded the *Social Service Review* in 1927 ([Wikipedia: Edith Abbott](https://en.wikipedia.org/wiki/Edith_Abbott)). Two points need checking against the English source because they could be source differences: the draft's "1902" start of graduate study at Nebraska (Wikipedia says 1903) and the claim that her mother was a Quaker. The core biographical dates and posts checked out correct, including Grace's 1878–1939 dates, the Children's Bureau 1921–34 and Addams's 1931 Nobel.

The page-break-aligned switches (ऐबट→एबॉट, ऐडम्स→एडम्स, वे→उसने) are the clearest diagnostic in the sample. They are what page-scoped translation without an enforced book-level glossary produces. This matches Pass-2's "whole-page chunks (≤3800 chars)" design.

## The visible page and the text layer are separate failures

The two layers fail independently, so they must be scored separately. **The visible page reads in correct word order** on body pages: p.13 shows "1909 में ऐबट ने शिकागो विश्वविद्यालय से राजनीति विज्ञान में पी.एम. की उपाधि प्राप्त की।" The scrambled strings exist **only in the extracted text layer**. The content stream is in logical order, but spaces are missing at 383 line-wraps and positional extractors re-sort the pre-base matra (ि) and reph (र्) by x-position. The PDF Association's standard explanation for this: Devanagari needs reordering and OpenType substitution (one font had **1,270 substitutions for 208 Unicode characters**), so ToUnicode mapping alone cannot restore logical text. Correct extraction needs real spaces, logical structure order and `/ActualText` spans, and many viewers ignore ActualText anyway ([Subach, PDF Association 2020](https://pdfa.org/wp-content/uploads/2020/06/OctoberPDFest-2020-Support-of-complex-scripts-in-PDF-Alexey-Subach.pdf)). Acrobat users still report Hindi Unicode PDFs whose search and copy/paste return broken text ([Adobe community](https://community.adobe.com/questions-9/hindi-unicode-pdf-search-and-copy-paste-issue-1629373)).

| Layer | Defects that live here | Who is hurt |
|---|---|---|
| **Visible page** | Content loss, orphans, sub-7 pt text, header-rule strike-through, TOC destruction, script bleed glyphs, untranslated titles, name drift, meaning errors | Print readers, proofreaders, reviewers |
| **Text layer** | 383 line-end glues, ≥55 within-line glues, geometric scrambling, no tags, no `/Lang`, no ActualText | Copy/paste, search, screen readers (accessibility), PDF→EPUB/DOCX conversion, library/indexing systems, plagiarism checkers and AI detectors |

The text layer matters commercially as well as technically. Any EPUB, DOCX or Kindle edition built from this PDF would carry glued words into every reflowable edition. KDP requires Unicode-compliant Hindi fonts and recommends .doc/.docx/.epub uploads ([KDP language guidelines](https://kdp.amazon.com/en_US/help/topic/G202124410)), so the ebook must come from the document model, not from the PDF. A garbled layer also makes good Hindi *look* machine-generated to any detector or reviewer who pastes it. That is one more reason the provenance correction later in this report matters.

**Caveat before engineering effort is committed:** the PDF's Producer field is **iLovePDF** (ModDate 19 Dec 2026), so the file was post-processed after KLINGUA exported it. The content stream is still in logical order, so iLovePDF is unlikely to be the main cause. Even so, **re-run the text-layer tests on a raw KLINGUA export** before concluding which component dropped the spaces.

## Replace "exact copy" with a document model and a real typesetter

Bbox overlay cannot produce a publishing-grade Hindi book. It puts Hindi into containers sized for English and shapes each box on its own. Every symptom above follows: truncation, mixed point sizes and header-slot leakage. The target architecture is the standard publishing one:

1. **Analyse the layout and classify blocks:** body, heading, running head/foot, page number, footnote, caption, figure, and a new **TOC** type. Rebuild paragraphs across line and page breaks (Docling, Marker/Surya, or PyMuPDF `get_text("dict")` plus heuristics).
2. **Store a canonical document model:** Markdown, HTML or JSON with stable paragraph and entry IDs. This also becomes the review and lineage unit.
3. **Translate at paragraph/entry level** (next section).
4. **Re-typeset into flowing frames** with one body size, one leading and widow/orphan control. Text runs onto new pages as needed. Regenerate running heads and the TOC from the typeset result.
5. **Export one master three ways:** tagged PDF (PDF/UA, `/Lang hi-IN`), EPUB3 (`lang="hi"`, embedded OFL font, no letter-spacing) and DOCX (paragraph styles, Hindi on the complex-script `w:cs` slot, fonts embedded).

**Engine choice.** For automation, use **Pandoc → LuaLaTeX (HarfBuzz renderer) or XeLaTeX** with `fontspec` (`Renderer=HarfBuzz, Script=Devanagari, Language=Hindi`) and `polyglossia`. This gives Knuth-Plass justification, widow/club penalties and automatic running heads. HarfBuzz integration into TeX is documented in [TUGboat 40:1](https://TUG.org/TUGboat/tb40-1/tb124hosny-harfbuzz.pdf). For human finishing, export ICML/DOCX to **InDesign 19+**, where HarfBuzz has been the World-Ready Composer's default shaper since October 2023 ([Adobe InDesign help](https://helpx.adobe.com/au/indesign/using/south-east-asian-scripts.html)). The World-Ready Paragraph Composer must be set in every style, because the Adobe Paragraph Composer is the usual cause of broken conjuncts ([Adobe community](https://community.adobe.com/questions-671/cannot-type-devanagari-conjunct-characters-with-world-ready-composer-on-hindi-as-document-language-866872)). Typst is a lighter option, but an open complaint says it breaks Indic lines early and leaves short lines mid-paragraph ([typst #6339](https://github.com/typst/typst/issues/6339)). Validate justification before adopting it. HTML→PDF engines inherit browser Devanagari gaps, such as letter-spacing splitting half-form conjuncts and dandas wrapping to line start ([W3C Devanagari Gap Analysis](https://www.w3.org/TR/deva-gap)).

**Fonts.** For body text: Tiro Devanagari Hindi, built explicitly for "Hindi norms" with Castoro as its Latin companion ([Google Design](https://design.google/library/the-modern-tiro-indic-collection-font)), or Noto Serif Devanagari ([Fontsource](https://fontsource.org/fonts/noto-serif-devanagari/about)). For headings: Mukta or Noto Sans Devanagari ([Fontsource Mukta](https://fontsource.org/fonts/mukta/about)). Retire the current mix of Noto Sans Devanagari ExtraBold and Helvetica digits. Common practice, not a cited standard, puts Hindi body text about 1–2 pt above the English equivalent with ~1.5–1.7× leading (e.g. 11–12 pt on 17–19 pt). Have the Hindi editor confirm it.

**Keep "exact copy" only as a review/preview mode.** Page-for-page parity helps reviewers compare against the source. It should never be the publishing output. Where parity is mandatory, flow at paragraph level into the union of the page's text columns at a single fixed size, and push overflow to an inserted continuation page.

**Short-term fix (days, not weeks).** If Stage 8 uses PyMuPDF's `insert_htmlbox`, which is likely given the PyMuPDF stack (an inference: the architecture note does not name the call), it already shapes Devanagari through HarfBuzz. By default it "repeats the layout at smaller scales" until content fits. `scale_low` caps the shrink, and the return tuple `(spare_height, scale)` reports `spare_height = -1` when content did not fit ([Artifex blog](https://artifex.com/blog/mastering-pdf-text-with-pymupdfs-insert-htmlbox-what-you-need-to-know)). Three changes would remove most class-1 and class-2 defects on the current architecture:

- Set `scale_low` so text cannot shrink below the body floor.
- Check every return code, and treat `spare_height == -1` or `scale` below the floor as a hard failure.
- Route the overflow to a continuation box or page instead of dropping it.

Whether MuPDF writes ActualText for HarfBuzz clusters is unverified. Test it rather than assume it.

**Text-layer acceptance test (any engine).** Generate a test page and extract it with `pdftotext`, PyMuPDF and Acrobat. NFC-normalise the output and diff it against the source Hindi. Gate on a character error rate of about 0 and exact word-count parity. The test strings must include ि, reph (र्क), conjuncts (क्ष, त्र, ज्ञ, द्ध), nukta (ज़, फ़) and ं/ँ.

## Translate by entry, lock the book bible, let a bake-off pick the model

**Chunk by entry, not by page.** In an encyclopaedia, each biography is a natural translation unit. Never split a sentence or paragraph across chunks; this alone removes the page-break artefacts in class 5. Per chunk, inject three kinds of context:

- only the locked name/term entries that occur in it (string-matched);
- a short running summary of the entry;
- the previous 2–3 sentence pairs.

Agentic memory of this kind works. DelTA locks each proper noun at first occurrence and keeps a rolling bilingual summary. It lifted En⇒X sCOMET from 81.22 to 84.36 and raised proper-noun consistency by up to **48.5 points** on a Chinese→English web-novel test ([DelTA](https://arxiv.org/html/2410.08143v1)). Hindi was not tested. Do not swing to whole-document prompting. A 2026 English–Korean study found document-level context gave no significant quality gain over sentence-level post-editing, raised GPT-4o-mini token use by ~6,040%, and made Qwen2.5-32B "degrade sharply" and hallucinate ([arXiv 2601.19410](https://www.arxiv.org/pdf/2601.19410)).

**Locked book bible, enforced after Pass-2.** The workflow:

1. Run NER over the whole English source for persons, organisations, places, degrees and titles.
2. Render each under the Central Hindi Directorate's 2024 standard ([CHD, देवनागरी लिपि एवं हिंदी वर्तनी का मानकीकरण, 2024](https://chd.education.gov.in/sites/default/files/devanagarilipiandhindivartanikamankikaran.pdf)):
   - transliterate as close to source pronunciation as possible (rule 3.15.2);
   - use **ऑ** for the English half-open "o" (कॉलेज, हॉल, ऑफ़िस, so Abbott → एबॉट);
   - nukta (क़ ख़ ग़ ज़ फ़) only for foreign sounds, and none on fully absorbed words (rules 2.4, 3.15.1);
   - no word-final halant except Sanskrit avyayas (3.8.3);
   - anusvara before a same-class consonant (rule 3.6.2, sub-clause 5).
3. A human editor approves the list once, and it is locked.
4. After Pass-2, fuzzy-match every Devanagari token against variants of each locked entry and flag any mismatch.
5. Lock degree abbreviations explicitly (Ph.M., M.S.W., LL.D.), which would have caught पी.एम.

Anchor social-work terminology in the **CSTT** glossaries at shabd.education.gov.in. CSTT has compiled 350+ dictionaries with 3 million+ head-words across 22 languages ([CSTT shabd](https://shabd.education.gov.in/index.html)), plus a Hindi definitional dictionary for humanities and social sciences ([CSTT](https://cstt.education.gov.in/definitional-dictionary-hindi-humanities-and-social-science)). Academic usage commonly gives समाज कार्य for "social work" and सामाजिक कार्यकर्ता for "social worker". Verify both on CSTT before locking. Encode register, honorifics for biographical subjects (वे/उन्होंने throughout), numerals, danda and nukta policy in one house style sheet injected into every pass. LanguageTool does not support Hindi ([LanguageTool languages](https://dev.languagetool.org/languages)), so grammar checking must come from deterministic CHD rules plus a constrained LLM pass that returns span-level edits, never free rewrites.

**Model: run a bake-off rather than trust a ranking.** No public human-evaluated English→Hindi ranking exists. WMT25 put en→hi only in its automatic-only subtrack. Gemini 2.5 Pro was the best system overall, in the top human cluster for 14 of 16 pairs. The top automatic system (Shy-hunyuan-MT) ranked lower with humans, which shows how automatic rankings mislead ([WMT25 Findings](https://aclanthology.org/2025.wmt-1.22.pdf)). On automatic en→hi AutoRank, Gemini 2.5 Pro scored 1.9 against GPT-4.1's 2.7 ([WMT25 preliminary ranking](https://arxiv.org/html/2508.14909v2)). Full-document completion in one pass was **95.1% for Gemini 2.5 Pro, 67.5% for Claude-4 and 65.6% for Qwen3-235B** ([WMT25 Findings](https://aclanthology.org/2025.wmt-1.22.pdf)). The draft's Korean, CJK and Thai tokens match the documented "language confusion" failure mode, which greedy decoding and few-shot prompting sharply reduce ([Marchisio et al.](https://arxiv.org/pdf/2406.20052)). Pass-2 runs at temperature 0.2; move translation passes to 0 or near 0.

The decision rule: run a **blind 20-page bake-off** of the current Qwen default, Claude Sonnet 4.6 (already selectable as `anthropic-claude-4.6-sonnet`) and a Gemini 2.5 Pro-class model. Use identical chunking, bible and gates for all three. A Hindi editor scores them with MQM, and the lowest penalty per 1,000 words wins. **Disclosure: the writer of this report runs on Claude.** That is one more reason the bake-off, not this report's opinion, should decide. `qwen3.8-max` could not be verified as a published model name. Also confirm from job logs which Pass-1 model actually ran, because the architecture's Known Gaps say Auto-Select can pick the 200M model instead of IndicTrans2 1B.

## Gates must judge the rendered page, not the segments

The architecture says "never ship a silently short page" and "failures → needs_manual_review". The draft shipped 10 orphan fragments and the missing p.12 sentences with no flag. The completeness gate checks segments before layout, so anything Stage 8 loses bypasses it. script_guard runs before Pass-2, so Pass-2 bleed bypasses it. QA logs were not provided, so it is unknown whether flags were raised and ignored or never raised. Either way, export was not blocked.

| Gate | Where it must run | Pass rule | On fail |
|---|---|---|---|
| script_guard | Every stage output: Pass-1, **Pass-2**, TOC, headings, final PDF text | Only Devanagari (U+0900–097F), allow-listed Latin tokens, digits, punctuation | Reject and retry at temperature 0, then flag |
| Completeness | **Rendered output**: extract text from the final PDF, NFC-normalise, align sentence-by-sentence against the English source (e.g. LaBSE) | 0 unaligned source sentences; length ratio inside a calibrated en→hi band | Block export |
| Consistency | After Pass-2 and on the final text | 100% of locked names, terms and abbreviations match | Auto-replace if exact, else flag |
| Numbers/dates | After Pass-2 and final | Every source number, year and date present | Flag |
| Layout | Final PDF | 0 body glyphs below floor; 0 text-on-rule collisions; TOC entries = chapter list | Block export |
| Text layer | Final PDF | CER ≈ 0 and exact word-count parity vs model text | Block export |

**Use metrics for routing only.** Neural metrics correlate only moderately with Hindi human judgement: segment-level Pearson ~0.53 for COMET-MQM, rising to ~0.62 for **IndicCOMET** (MIT-licensed) ([IndicMT Eval](https://arxiv.org/html/2212.10180v2)). A 2025 benchmark found Hindi ranks **lowest** in metric–human agreement, LLM judges included, with pooled correlations around 0.25–0.29 ([ITEM, arXiv 2510.07061](https://arxiv.org/html/2510.07061v1)). Use IndicCOMET, QE and an LLM-judge MQM pass to rank segments for human attention, never as the publish gate. The publish gate is **human MQM on sampled chapters**: Minor 1, Major 5, Critical 25, normalised per 1,000 words. Under that scheme, "10 minor errors OR 2 major errors per 1000 words" scores 99, and in many systems a single critical error fails the sample ([Multi-Range Theory of Translation Quality Measurement](https://arxiv.org/html/2405.16969v1)). A defensible threshold for published non-fiction is **≤5 penalty points per 1,000 words with zero critical errors**. This is illustrative, because no Hindi-specific publisher threshold was found.

## Human post-editing is what "publishing grade" costs

"Human-grade" output means **full post-editing** under ISO 18587: qualified post-editors working to quality comparable to human translation. The standard is being revised to mirror ISO 17100, with a revision expected around October 2026 ([ATC on the ISO 18587 revision](https://atc.org.uk/wp-content/uploads/ISO-Blog-18587-Machine-translation-post-editing.pdf); [ISO 18587](https://www.iso.org/standard/62970.html)). The minimum chain for print is four people:

1. **Post-editor**: bilingual Hindi professional, working in a paragraph-level EN|HI view. KLINGUA's existing `is_human_locked` mechanism protects these edits.
2. **Reviser**: a second person.
3. **Subject expert**: checks social-work terms and biographical facts.
4. **Proofreader**: monolingual, on typeset pages.

ISO 17100's mandatory second-person revision was not verified from a primary source.

For costing, an IIIT Hyderabad study of en→hi professionals measured **~979 words/hour post-editing NMT vs ~359 from scratch** (+172%, 2021, 200 news sentences), with quality not significantly different ([Ahsan et al.](https://www.arxiv.org/pdf/2112.09841)). At those rates, a 100,000-word volume needs about **102 hours of post-editing vs ~279 hours of fresh translation**, before revision and proofreading. Academic biography will run slower than news.

Two non-negotiables sit outside engineering:

- **KDP:** Amazon states that **"Auto-translated text isn't acceptable unless a fluent speaker reviews it"** ([KDP language guidelines](https://kdp.amazon.com/en_US/help/topic/G202124410)).
- **Translation rights:** under India's Copyright Act 1957, **Section 14(a)(v)**, the right "to make any translation of the work" belongs exclusively to the copyright holder ([Copyright Act, Chapter III](https://copyright.gov.in/Copyright_Act_1957/chapter_iii.html)). The Hindi edition needs a translation licence unless the work is public domain.

## 30/60/90-day roadmap with measurable exits

Every acceptance test reruns the **same 20 pages** so results compare directly with this baseline.

| Phase | Work | Owner (role) | Acceptance criteria |
|---|---|---|---|
| **Days 0–30: stop the bleeding** | Re-test a raw (non-iLovePDF) export. Add `insert_htmlbox` return-code checks, a `scale_low` floor and overflow routing. Run script_guard on Pass-2, TOC and final PDF. Add the rendered-page completeness gate and block export on any gate failure. Lock names for these 20 pages. Set translation temperature to ~0. | Engineering lead; pipeline engineer | 0 body glyphs < 7 pt (baseline 26.5%); 0 foreign-script characters (baseline 9); 0 orphan fragments (baseline 10); 1 spelling per locked name (baseline 2–3); p.12 preface complete; export blocked on any failing gate (demonstrated with a seeded failure) |
| **Days 31–60: rebuild the spine** | Structured document model with TOC and running-head types. Pandoc → LuaLaTeX/XeLaTeX templates (Tiro/Noto Serif, one size, widow/orphan control). Tagged PDF + EPUB3 + DOCX from one master. Entry-level chunking. CHD/CSTT book bible with post-Pass-2 enforcement. Run the blind bake-off. | Typesetting engineer; ML engineer; Hindi managing editor | Text layer: CER ≈ 0 and exact word-count parity in pdftotext and PyMuPDF on all 18 text pages (baseline 383 line-end glues); TOC 100% complete with correct page refs; C-grade blocks ≤ 5% (baseline 32%); bake-off decision recorded with MQM scores per model |
| **Days 61–90: human-grade pilot** | Full chain (post-editor → reviser → subject expert → proofreader) on one complete letter-section. InDesign 19+ finishing path for print. Rights clearance. Lineage-based provenance report per output. | Hindi managing editor; rights/publishing manager; QA lead | Human MQM ≤ 5 penalty points per 1,000 words, 0 critical, on ≥ 2,000 sampled words; measured post-editing words/hour logged against the 979 benchmark; KDP-ready EPUB/DOCX passing Unicode and fluent-review requirements; signed translation licence on file |

## Correction: the passage judged "probably human-written" came from this app

Earlier in this conversation, the assistant judged a Hindi passage the user pasted as **"probably human-written (~70–75%)"**. That verdict was wrong. The passage is very likely KLINGUA's own output (inference, high confidence). Three pieces of evidence point there:

- It opens with "या मानसिक क्षमता।". This is the same orphan fragment that opens the draft's p.12, the tail of a sentence split across the p.11/12 break.
- Its closing sentence, "जो पेशा कभी सामाजिक नियंत्रण में अधिक लिप्त रहा था, वह अब सामाजिक सशक्तिकरण की ओर अधिक केंद्रित हो गया है", appears word-for-word in p.12's text stream (with glued spaces: "अधिकलिप्त", "अबसामाजिकसशक्तिकरण").
- The middle wording differs and includes the poverty-as-disease sentence that is missing from p.12. That points to another run, or an edited version, of the same pipeline output. It also suggests the translation existed upstream and was dropped at Stage 8.

The lesson: **style-based human-vs-AI judgements are unreliable for Hindi, and that includes this assistant's.** Hindi already has the weakest metric–human agreement of the languages benchmarked ([ITEM](https://arxiv.org/html/2510.07061v1)), and a fluent LLM post-edit is designed to read as human. Provenance is the only reliable evidence: job logs, model IDs, segment lineage and human-edit locks. KLINGUA already writes `book_lineage_store` and marks `is_human_locked` edits. Its own architecture describes `human_authenticity_gate` as "advisory, not authorship proof". Use lineage to produce a per-segment record (MT model → Pass-2 model → human editor) for every published book, and stop relying on detectors.

## What this audit could not measure

- **No English source PDF**, so silent omissions inside fluent paragraphs could not be measured. Only seam and fragment losses were detectable, and the true loss rate is likely higher.
- **No raw KLINGUA export and no QA dashboard or logs**, so the text-layer mechanism and the question of whether gates fired are inferred, not confirmed.
- **Some facts were checked only against Wikipedia** (the 1902 vs 1903 study date, the Quaker reference). The source book may differ.
- The A/B/C grades are one reviewer's judgement (±10 points).
- Hindi size and leading norms, hyphenation support, and ActualText emission by PyMuPDF, Typst or LuaLaTeX are practice-based or untested.
- No public en→hi human ranking or 2024–26 book-length post-editing throughput study exists to replace the 2021 news figure.

## Conclusion

The draft shows that KLINGUA's translation core is closer to publishing grade than its output suggests. About half the blocks already read cleanly, and most visible damage was done *after* translation. Spending first on a better model would therefore buy the least. The higher-return moves are architectural:

- treat the book as a structured document rather than a set of boxes;
- run gates on what the reader actually receives, not on intermediate segments.

The second implication is organisational. "Publishing grade" is a claim about process and provenance, not about a model or a detector score. The durable advantage for KLINGUA is to make every published page traceable: source, model, gate results, human editor. That record satisfies KDP, the rights holder and any reader who asks whether a human stood behind the text. No stylistic judgement, the assistant's included, can provide it.

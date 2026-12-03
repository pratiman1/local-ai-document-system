/**
 * UTTARLIPI Central Offline-First Reactive Store
 * Stores original OCR text separately from translations + 7-day reversible Trash.
 */

import { LANGUAGES } from "./catalog.js";

const STORAGE_KEY = "uttarlipi_spec_state_v2";

function createInitialBooks() {
  return [
    {
      id: "book_1",
      title: "Indian Manuscripts & Archive Guide",
      author: "Dr. R. Narayanan",
      kind: "scanned",
      scannedDate: "2 Dec",
      sourceLang: "eng",
      targetLang: "hin",
      sizeMb: 4.2,
      totalPages: 28,
      currentPage: 12,
      favorite: true,
      downloaded: true,
      status: "normal", // normal | downloading | error
      bookmarks: [1, 12],
      highlights: [
        { id: "hl_1", page: 1, color: "yellow", text: "Preserving regional manuscripts offline", note: "Important intro quote" },
      ],
      savedWords: ["manuscript"],
      pages: [
        {
          pageNumber: 1,
          hasHandwriting: true,
          originalOcrBlocks: [
            { type: "heading", text: "Chapter 1: Living Libraries" },
            { type: "paragraph", text: "Preserving regional manuscripts in a local archive protects cultural heritage for offline readers." },
            {
              type: "table",
              headers: ["Script", "Base Size", "Direction"],
              rows: [
                ["Devanagari (Hindi)", "18sp", "LTR"],
                ["Arabic / Urdu", "19sp", "RTL"],
                ["Chinese (SC/TC)", "17sp", "LTR"],
              ],
            },
            { type: "diagram", caption: "Figure 1: Layered palm-leaf manuscript diagram" },
          ],
          translationsByLang: {
            hin: [
              { type: "heading", text: "अध्याय 1: जीवंत पुस्तकालय" },
              { type: "paragraph", text: "स्थानीय अभिलेखागार में क्षेत्रीय पांडुलिपियों का संरक्षण ऑफ़लाइन पाठकों के लिए सांस्कृतिक विरासत को सुरक्षित रखता है।" },
              {
                type: "table",
                headers: ["लिपि", "आकार", "दिशा"],
                rows: [
                  ["देवनागरी (हिन्दी)", "18sp", "LTR"],
                  ["अरबी / उर्दू", "19sp", "RTL"],
                  ["चीनी", "17sp", "LTR"],
                ],
              },
              { type: "diagram", caption: "चित्र 1: ताड़पत्र पांडुलिपि आरेख" },
            ],
            ara: [
              { type: "heading", text: "الفصل 1: المكتبات الحية" },
              { type: "paragraph", text: "إن حفظ المخطوطات الإقليمية في أرشيف محلي يحمي التراث الثقافي للقراء دون اتصال بالإنترنت." },
              {
                type: "table",
                headers: ["الخط", "الحجم", "الاتجاه"],
                rows: [
                  ["ديوناغري", "18sp", "LTR"],
                  ["العربية / الأردية", "19sp", "RTL"],
                  ["الصينية", "17sp", "LTR"],
                ],
              },
              { type: "diagram", caption: "الشكل 1: رسم تخطيطي للمخطوطات" },
            ],
            urd: [
              { type: "heading", text: "باب 1: زندہ کتب خانے" },
              { type: "paragraph", text: "مقامی آرکائیو میں علاقائی مخطوطات کا تحفظ آف لائن قارئین کے لیے ثقافتی ورثہ محفوظ رکھتا ہے۔" },
              {
                type: "table",
                headers: ["رسم الخط", "سائز", "سمت"],
                rows: [
                  ["دیوناگری", "18sp", "LTR"],
                  ["عربی / اردو", "19sp", "RTL"],
                  ["چینی", "17sp", "LTR"],
                ],
              },
              { type: "diagram", caption: "تصویر 1: مخطوطہ کا خاکہ" },
            ],
          },
        },
        {
          pageNumber: 2,
          hasHandwriting: false,
          originalOcrBlocks: [
            { type: "heading", text: "Chapter 2: Offline Study Notes" },
            { type: "paragraph", text: "Every manuscript scanned once can be read in any installed language without re-scanning." },
          ],
          translationsByLang: {
            hin: [
              { type: "heading", text: "अध्याय 2: ऑफ़लाइन अध्ययन नोट्स" },
              { type: "paragraph", text: "एक बार स्कैन की गई प्रत्येक पांडुलिपि बिना दोबारा स्कैन किए किसी भी स्थापित भाषा में पढ़ी जा सकती है।" },
            ],
          },
        },
      ],
    },
    {
      id: "book_2",
      title: "Deccan Poetry & Arabic Letters",
      author: "Mirza Archive",
      kind: "pdf",
      scannedDate: "1 Dec",
      sourceLang: "eng",
      targetLang: "urd",
      sizeMb: 8.6,
      totalPages: 42,
      currentPage: 1,
      favorite: false,
      downloaded: true,
      status: "normal",
      bookmarks: [],
      highlights: [],
      savedWords: [],
      pages: [
        {
          pageNumber: 1,
          hasHandwriting: false,
          originalOcrBlocks: [
            { type: "heading", text: "Letter I — Deccan Archive" },
            { type: "paragraph", text: "Clear typography respects every script and lets the reader focus calmly." },
          ],
          translationsByLang: {
            urd: [
              { type: "heading", text: "خط اول — دکن آرکائیو" },
              { type: "paragraph", text: "واضح خطاطی ہر رسم الخط کا احترام کرتی ہے اور قاری کو سکون سے پڑھنے دیتی ہے۔" },
            ],
          },
        },
      ],
    },
  ];
}

function createDefaultState() {
  return {
    route: "home", // onboarding_lang | onboarding_packs | home | library | scan | scan_review | import_pdf | processing | reader | book_details | languages | settings
    isOnline: true,
    wifiOnly: true,
    lowBatteryPause: false,
    theme: "light", // light | dark | sepia | high-contrast
    reduceMotion: false,
    uiFontScale: 1.0,
    readerFontSize: 17, // 14..28
    ocrQuality: "balanced", // fast | balanced | accurate
    cacheMb: 120,
    readInLang: "hin",
    scanInLangs: ["eng"],
    libraryFilter: "all", // all | scanned | pdf | downloaded | favorites
    libraryQuery: "",
    libraryView: "grid", // grid | list
    librarySort: "recent", // recent | title | size
    cameraPermGranted: false,
    scannerQuality: "good", // good | dark | closer | steady | glare
    scannerFlash: false,
    scannerBatch: true,
    capturedPages: [
      { id: "cp_1", pageNumber: 1, rotation: 0, enhanced: true, blurry: false },
      { id: "cp_2", pageNumber: 2, rotation: 0, enhanced: true, blurry: false },
      { id: "cp_3", pageNumber: 3, rotation: 0, enhanced: true, blurry: true },
    ],
    packs: LANGUAGES.map((l) => ({ ...l })),
    books: createInitialBooks(),
    trashBooks: [],
    activeBookId: "book_1",
    activePageNumber: 1,
    readerMode: "translated", // translated | original | dual
    showOriginalScanImage: false,
    toolbarVisible: true,
    ttsPlaying: false,
    ttsSpeed: 1.0,
    jobs: [
      {
        id: "job_ocr_1",
        title: "Regional_History_28p.pdf",
        sourceLang: "eng",
        targetLang: "hin",
        totalPages: 28,
        completedPages: 12,
        failedPages: [7, 19],
        timeLeft: "1m 10s",
        status: "failed", // loading | paused | failed | done
      },
    ],
    modal: null, // null | { type: 'lang_switcher' | 'dictionary' | 'in_book_search' | 'reader_prefs', payload }
    liveAnnouncement: "",
  };
}

let _state = createDefaultState();
const _listeners = new Set();

try {
  const saved = typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
  if (saved) _state = { ..._state, ...JSON.parse(saved), modal: null };
} catch (_e) {}

export function getState() { return _state; }

export function setState(patch) {
  _state = typeof patch === "function" ? patch(_state) : { ..._state, ...patch };
  try {
    if (typeof localStorage !== "undefined") {
      const { modal, ...persistable } = _state;
      localStorage.setItem(STORAGE_KEY, JSON.stringify(persistable));
    }
  } catch (_e) {}
  for (const fn of _listeners) fn(_state);
}

export function subscribe(fn) {
  _listeners.add(fn);
  return () => _listeners.delete(fn);
}

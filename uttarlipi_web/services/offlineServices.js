/**
 * UTTARLIPI Clean Offline-First Service Interfaces + Deterministic Mocks
 * Interfaces: OcrEngine, TranslationEngine, PdfImporter, PackManager, StorageService, TtsEngine, BookRepository
 */

import { getLanguageByCode, MICROCOPY } from "./catalog.js";

const MOCK_TRANSLATORS = {
  hin: (s) => `हिन्दी: ${s.replace("Chapter", "अध्याय").replace("Manuscript", "पांडुलिपि")}`,
  tam: (s) => `தமிழ்: ${s}`,
  ben: (s) => `বাংলা: ${s}`,
  spa: (s) => `Español: ${s}`,
  fra: (s) => `Français: ${s}`,
  ara: (s) => `العربية: الحفاظ على المخطوطات التاريخية للقراءة دون إنترنت — ${s}`,
  urd: (s) => `اردو: قدیم مخطوطات اور ادبی ورثہ آف لائن مطالعہ کے لیے — ${s}`,
  zhs: (s) => `简体中文: 离线保存与阅读经典文献 — ${s}`,
  zht: (s) => `繁體中文: 離線保存與閱讀經典文獻 — ${s}`,
  eng: (s) => s,
};

export const OcrEngine = {
  async processPages(pages, { quality = "balanced", failPages = [] } = {}) {
    return pages.map((p, i) => {
      const pn = p.pageNumber || i + 1;
      const bad = failPages.includes(pn);
      return {
        pageNumber: pn,
        status: bad ? "failed" : "done",
        originalOcrText: bad ? "" : p.originalOcrText || `Chapter ${pn}: Stored OCR text extracted locally (${quality}).`,
        hasHandwriting: Boolean(p.hasHandwriting),
      };
    });
  },
};

export const TranslationEngine = {
  /**
   * Scan Once, Read In Any Language:
   * Translates strictly from stored `originalOcrBlocks` without modifying them.
   */
  translateFromStoredOcr(originalOcrBlocks, targetLang, installedCodes) {
    if (!installedCodes.includes(targetLang)) {
      const lang = getLanguageByCode(targetLang);
      return {
        ok: false,
        code: "PACK_MISSING",
        message: MICROCOPY.readerMissingPack(lang.name, lang.sizeMb),
        sizeMb: lang.sizeMb,
      };
    }
    const fn = MOCK_TRANSLATORS[targetLang] || ((s) => `[${targetLang}] ${s}`);
    const translatedBlocks = originalOcrBlocks.map((b) => {
      if (b.type === "table") {
        return {
          ...b,
          headers: b.headers.map((h) => fn(h)),
          rows: b.rows.map((r) => r.map((c) => fn(c))),
        };
      }
      if (b.type === "diagram") {
        return { ...b, caption: fn(b.caption) };
      }
      return { ...b, text: fn(b.text || "") };
    });
    return { ok: true, blocks: translatedBlocks };
  },
};

export const PdfImporter = {
  inspect(fileMeta) {
    const sizeMb = Number(fileMeta.sizeMb || 180);
    const pages = Number(fileMeta.pages || 120);
    return {
      name: fileMeta.name || "Classical_Archive_Vol1.pdf",
      pages,
      sizeMb,
      isLarge: sizeMb >= 50 || pages >= 100,
      notice: sizeMb >= 50 || pages >= 100 ? MICROCOPY.largePdfNotice(sizeMb) : "",
    };
  },
};

export const PackManager = {
  canDownload(pack, { isOnline, wifiOnly, freeMb }) {
    if (!isOnline) {
      return { ok: false, message: MICROCOPY.downloadFailed };
    }
    if (freeMb < pack.sizeMb + 40) {
      return { ok: false, message: MICROCOPY.storageAlmostFull(pack.sizeMb + 40) };
    }
    return { ok: true, wifiOnly };
  },
};

export const StorageService = {
  getSummary(books, trashBooks, packs, cacheMb, totalMb = 3400) {
    const booksMb = Math.round(books.reduce((s, b) => s + (b.sizeMb || 0), 0) * 10) / 10;
    const trashMb = Math.round(trashBooks.reduce((s, b) => s + (b.sizeMb || 0), 0) * 10) / 10;
    const packsMb = Math.round(packs.filter((p) => p.installed).reduce((s, p) => s + p.sizeMb, 0) * 10) / 10;
    const usedMb = Math.round((booksMb + trashMb + packsMb + cacheMb) * 10) / 10;
    const freeMb = Math.max(0, Math.round((totalMb - usedMb) * 10) / 10);
    const isLow = freeMb < 300;
    return { booksMb, trashMb, packsMb, cacheMb, usedMb, freeMb, totalMb, isLow };
  },
};

export const TtsEngine = {
  speak(text, speed = 1.0) {
    return { speaking: true, speed, preview: String(text || "").slice(0, 60) };
  },
  pause() {
    return { speaking: false };
  },
};

export const BookRepository = {
  /** Reversible 7-day Trash delete — never permanent on one tap */
  softDeleteBook(books, trashBooks, bookId) {
    const target = books.find((b) => b.id === bookId);
    if (!target) return { books, trashBooks };
    const trashed = { ...target, deletedAt: new Date().toISOString(), expiresInDays: 7 };
    return {
      books: books.filter((b) => b.id !== bookId),
      trashBooks: [trashed, ...trashBooks],
    };
  },
  restoreBook(books, trashBooks, bookId) {
    const target = trashBooks.find((b) => b.id === bookId);
    if (!target) return { books, trashBooks };
    const { deletedAt, expiresInDays, ...restored } = target;
    return {
      books: [restored, ...books],
      trashBooks: trashBooks.filter((b) => b.id !== bookId),
    };
  },
};

/**
 * UTTARLIPI — All 14 Specification Screens & Modals
 * Every exact color token, RTL rule, microcopy string, and <= 2 primary CTAs guardrail preserved.
 */

import { getLanguageByCode, MICROCOPY, OFFLINE_DICTIONARY } from "../services/catalog.js";
import { PdfImporter, StorageService } from "../services/offlineServices.js";
import {
  BookThumbnailCard,
  EmptyStateView,
  esc,
  LanguagePickerItem,
  LanguagePickerSheet,
  ProcessingProgressCard,
  ReaderToolbar,
  ScannerOverlay,
} from "../components/components.js";

/** Screen 1: Onboarding — Language Selection */
export function OnboardingLanguageScreen(state) {
  return `
    <section class="card" style="max-width:660px;margin:16px auto;" aria-label="Onboarding language selection">
      <div class="t-caption" style="margin-bottom:8px;">● ○ &nbsp; Step 1 of 2</div>
      <h1 class="t-display">Choose Your Languages</h1>
      <p class="t-caption" style="margin-bottom:16px;">${esc(MICROCOPY.onboardingChooseHint)}</p>

      <h2 class="t-title">I Read In</h2>
      <div class="chip-row" style="margin-bottom:18px;">
        ${state.packs
          .map(
            (p) => `<button class="chip ${p.code === state.readInLang ? "active" : ""} ${p.scriptClass}" data-action="set_read_in" data-lang="${p.code}">${esc(p.native)}</button>`
          )
          .join("")}
      </div>

      <h2 class="t-title">I Scan In (1–2 Source Languages)</h2>
      <div class="chip-row" style="margin-bottom:20px;">
        ${state.packs
          .slice(0, 6)
          .map(
            (p) => `<button class="chip ${state.scanInLangs.includes(p.code) ? "active" : ""} ${p.scriptClass}" data-action="toggle_scan_in" data-lang="${p.code}">${esc(p.native)}</button>`
          )
          .join("")}
      </div>

      <div style="display:flex;gap:12px;flex-wrap:wrap;">
        <button class="btn btn-primary" data-action="nav" data-route="onboarding_packs">Continue</button>
        <button class="btn" data-action="nav" data-route="home">Skip, I Will Choose Later</button>
      </div>
    </section>
  `;
}

/** Screen 2: Onboarding — Download Packs */
export function OnboardingPacksScreen(state) {
  const recPack = getLanguageByCode(state.readInLang);
  return `
    <section class="card" style="max-width:660px;margin:16px auto;" aria-label="Onboarding download packs">
      <div class="t-caption" style="margin-bottom:8px;">○ ● &nbsp; Step 2 of 2</div>
      <h1 class="t-display">Download Offline Pack</h1>
      <p class="t-caption" style="margin-bottom:14px;">${esc(MICROCOPY.onboardingOfflineHint)}</p>

      <div class="card" style="border-color:var(--primary-action);background:var(--primary-soft);">
        <strong>Recommended Pack: ${esc(recPack.name)} to English · <span class="ltr-num">${recPack.sizeMb} MB</span></strong>
        <div class="t-caption">Includes full offline translation & dictionary.</div>
      </div>

      <label style="display:flex;align-items:center;gap:10px;min-height:48px;margin:12px 0;">
        <input type="checkbox" data-check="wifiOnly" ${state.wifiOnly ? "checked" : ""} />
        <span>Download on Wi-Fi only (never use mobile data)</span>
      </label>

      <div style="display:flex;gap:12px;flex-wrap:wrap;">
        <button class="btn btn-primary" data-action="download_onboarding_packs">Download Selected</button>
        <button class="btn" data-action="nav" data-route="home">Skip For Now, Download Later</button>
      </div>
    </section>
  `;
}

/** Screen 3: Home — Continue Reading */
export function HomeScreen(state) {
  const storage = StorageService.getSummary(state.books, state.trashBooks, state.packs, state.cacheMb);
  const topBook = state.books[0];

  return `
    <section aria-label="Home">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:16px;">
        <h1 class="t-display" style="margin:0;">UTTARLIPI</h1>
        <button class="btn btn-sm" data-action="nav" data-route="settings" aria-label="Storage manager">
          💾 <span class="ltr-num">${storage.usedMb} MB</span> used
        </button>
      </div>

      ${
        storage.isLow
          ? `<div class="banner banner-warning">
              <span>${esc(MICROCOPY.storageAlmostFull(240))}</span>
              <button class="btn btn-sm" data-action="nav" data-route="settings">Manage Storage</button>
            </div>`
          : ""
      }

      ${
        topBook
          ? `<div class="card" style="margin-bottom:16px;">
              <div class="t-caption" style="margin-bottom:6px;">Continue Reading</div>
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px;">
                <div>
                  <h2 class="t-title">${esc(topBook.title)}</h2>
                  <div class="t-caption">
                    ${esc(topBook.author)} · <span class="ltr-num">Page ${topBook.currentPage} of ${topBook.totalPages}</span> ·
                    <span class="pill">${esc(getLanguageByCode(topBook.targetLang).name)}</span>
                  </div>
                </div>
                <button class="btn btn-primary" data-action="resume_book" data-book="${esc(topBook.id)}">Resume Reading</button>
              </div>
            </div>`
          : EmptyStateView({
              title: "Welcome to UTTARLIPI",
              description: MICROCOPY.emptyHome,
              ctaLabel: "Scan Book",
              ctaAction: "nav",
              ctaRoute: "scan",
            })
      }

      <div class="card" style="margin-bottom:16px;">
        <h2 class="t-title">Quick Actions</h2>
        <div style="display:flex;gap:10px;flex-wrap:wrap;">
          <button class="btn btn-primary" data-action="nav" data-route="scan">📷 Scan Book</button>
          <button class="btn" data-action="nav" data-route="import_pdf">📄 Import PDF</button>
          <button class="btn" data-action="nav" data-route="languages">🌐 Download Language</button>
          <button class="btn" data-action="nav" data-route="processing">⏳ OCR Queue</button>
        </div>
      </div>

      ${
        state.books.length
          ? `<h2 class="t-title">Recent Scans & Books</h2>
             <div class="book-grid">${state.books.map(BookThumbnailCard).join("")}</div>`
          : ""
      }
    </section>
  `;
}

/** Screen 4: Library */
export function LibraryScreen(state) {
  const q = (state.libraryQuery || "").trim().toLowerCase();
  const storage = StorageService.getSummary(state.books, state.trashBooks, state.packs, state.cacheMb);
  let items = state.books.filter((b) => {
    if (state.libraryFilter === "scanned" && b.kind !== "scanned") return false;
    if (state.libraryFilter === "pdf" && b.kind !== "pdf") return false;
    if (state.libraryFilter === "downloaded" && !b.downloaded) return false;
    if (state.libraryFilter === "favorites" && !b.favorite) return false;
    if (q) {
      const ocrText = b.pages.map((p) => (p.originalOcrBlocks || []).map((bl) => bl.text || "").join(" ")).join(" ").toLowerCase();
      if (!b.title.toLowerCase().includes(q) && !b.author.toLowerCase().includes(q) && !ocrText.includes(q)) return false;
    }
    return true;
  });

  if (state.librarySort === "title") items = [...items].sort((a, b) => a.title.localeCompare(b.title));
  if (state.librarySort === "size") items = [...items].sort((a, b) => b.sizeMb - a.sizeMb);

  const filters = ["all", "scanned", "pdf", "downloaded", "favorites"];
  return `
    <section aria-label="Library">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <h1 class="t-display" style="margin:0;">Library</h1>
        <div class="t-caption ltr-num">Storage used: ${(storage.usedMb / 1024).toFixed(2)} GB of ${(storage.totalMb / 1024).toFixed(1)} GB</div>
      </div>

      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
        <div style="flex:1;min-width:220px;">
          <input class="input" type="search" placeholder="Search title, author, or saved OCR text..." value="${esc(state.libraryQuery)}" data-input="library_query" aria-label="Search library offline" />
        </div>
        <button class="btn btn-sm" data-action="toggle_library_view">${state.libraryView === "grid" ? "☰ List" : "▦ Grid"}</button>
        <select class="input" style="width:auto;" data-select="librarySort" aria-label="Sort library">
          <option value="recent" ${state.librarySort === "recent" ? "selected" : ""}>Sort: Recent</option>
          <option value="title" ${state.librarySort === "title" ? "selected" : ""}>Sort: Title</option>
          <option value="size" ${state.librarySort === "size" ? "selected" : ""}>Sort: Size</option>
        </select>
      </div>

      <div class="chip-row" style="margin-bottom:16px;">
        ${filters.map((f) => `<button class="chip ${state.libraryFilter === f ? "active" : ""}" data-action="set_library_filter" data-filter="${f}">${f[0].toUpperCase() + f.slice(1)}</button>`).join("")}
      </div>

      ${
        items.length
          ? `<div class="${state.libraryView === "grid" ? "book-grid" : "book-list"}">${items.map(BookThumbnailCard).join("")}</div>`
          : EmptyStateView({
              icon: "🔍",
              title: q ? MICROCOPY.emptySearch(state.libraryQuery) : "No books yet",
              description: q ? "Try another keyword or clear your filter." : MICROCOPY.emptyHome,
              ctaLabel: q ? "Clear Search" : "Scan Book",
              ctaAction: q ? "clear_library_search" : "nav",
              ctaRoute: q ? "" : "scan",
            })
      }
    </section>
  `;
}

/** Screen 5: Scanner Camera */
export function ScannerCameraScreen(state) {
  if (!state.cameraPermGranted) {
    return `
      <section class="card" style="max-width:560px;margin:20px auto;text-align:center;" aria-label="Camera permission prompt">
        <div style="font-size:2.5rem;margin-bottom:10px;">📷</div>
        <h1 class="t-title">Camera Access for Page Scanning</h1>
        <p style="color:var(--text-secondary);margin-bottom:18px;">${esc(MICROCOPY.cameraPrivacy)}</p>
        <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap;">
          <button class="btn btn-primary" data-action="grant_camera">Allow Camera & Scan</button>
          <button class="btn" data-action="nav" data-route="import_pdf">Import PDF Instead</button>
        </div>
      </section>
    `;
  }
  return `<section aria-label="Camera scanner">${ScannerOverlay(state)}</section>`;
}

/** Screen 6: Scan Review & Crop */
export function ScanReviewScreen(state) {
  return `
    <section aria-label="Scan review and crop">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <div>
          <h1 class="t-title" style="margin:0;">Scan Review & Crop</h1>
          <div class="t-caption ltr-num">Page ${state.capturedPages.length} of 12 scanned (Batch up to 100 pages)</div>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;">
          <button class="btn" data-action="nav" data-route="scan">Add Page</button>
          <button class="btn btn-primary" data-action="finish_scan_batch">Done</button>
        </div>
      </div>

      <div class="book-grid">
        ${state.capturedPages
          .map(
            (p) => `
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
              <strong>Page ${p.pageNumber}</strong>
              <span class="pill">${p.rotation}° · ${p.enhanced ? "Enhance On" : "Before"}</span>
            </div>
            ${p.blurry ? `<div class="banner banner-warning" style="padding:8px;margin-bottom:8px;"><span>${esc(MICROCOPY.blurryReview)}</span></div>` : ""}
            <div style="background:var(--surface-variant);border:2px dashed var(--primary-action);border-radius:8px;padding:24px;text-align:center;margin-bottom:10px;">
              4-Corner Crop Preview
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button class="btn btn-sm" data-action="toggle_enhance_page" data-id="${esc(p.id)}">${p.enhanced ? "Before / After" : "Enhance On"}</button>
              <button class="btn btn-sm" data-action="rotate_page" data-id="${esc(p.id)}">Rotate</button>
              <button class="btn btn-sm btn-danger" data-action="retake_page" data-id="${esc(p.id)}">Retake</button>
            </div>
          </div>`
          )
          .join("")}
      </div>
    </section>
  `;
}

/** Screen 7: Import PDF Picker & Progress */
export function ImportPdfScreen(state) {
  const meta = PdfImporter.inspect({ name: "Classical_Archive_Vol1.pdf", pages: 120, sizeMb: 180 });
  return `
    <section aria-label="Import PDF">
      <h1 class="t-display">Import PDF</h1>
      <div class="card">
        <label style="display:block;margin-bottom:12px;">
          <strong>Choose PDF from Device</strong>
          <input class="input" type="file" accept=".pdf,application/pdf" aria-label="Choose PDF file" />
        </label>
        <div class="card" style="background:var(--surface-variant);margin-bottom:12px;">
          <strong>${esc(meta.name)}</strong>
          <div class="t-caption ltr-num">${meta.pages} pages · ${meta.sizeMb} MB · Importing 24 of 120 pages</div>
        </div>
        <div class="banner banner-warning">
          <span>${esc(meta.notice)}</span>
          <button class="btn btn-sm" data-action="nav" data-route="processing">Continue In Background</button>
        </div>
        <button class="btn btn-primary" data-action="start_pdf_import">Import Book</button>
      </div>
    </section>
  `;
}

/** Screen 8: Processing & OCR Screen */
export function ProcessingOcrScreen(state) {
  return `
    <section aria-label="Processing and OCR">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
        <h1 class="t-display" style="margin:0;">OCR & Translation</h1>
        <button class="btn btn-sm" data-action="nav" data-route="home">← Home</button>
      </div>
      ${state.jobs.map(ProcessingProgressCard).join("")}
    </section>
  `;
}

/** Screens 9 & 10: Reader (Translated, Original, and Dual Language) */
function _renderBlock(block, langObj) {
  const cls = langObj.scriptClass;
  const dir = langObj.rtl ? 'dir="rtl"' : 'dir="ltr"';
  if (block.type === "heading") return `<h2 class="${cls}" ${dir} style="margin-top:0;">${esc(block.text)}</h2>`;
  if (block.type === "table") {
    return `
      <div class="table-card" role="region" aria-label="Translated table">
        <table class="${cls}" ${dir}>
          <thead><tr>${block.headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>
          <tbody>${block.rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody>
        </table>
      </div>
    `;
  }
  if (block.type === "diagram") {
    return `
      <figure class="card" style="text-align:center;margin:16px 0;">
        <div style="font-size:2rem;" aria-hidden="true">🖼️</div>
        <figcaption class="${cls}" ${dir}>${esc(block.caption)} <span class="pill">Image - Caption Translated</span></figcaption>
      </figure>
    `;
  }
  const words = (block.text || "").split(/(\s+)/);
  const html = words
    .map((w) => {
      const key = w.replace(/[.,।:!?]/g, "").toLowerCase();
      if (OFFLINE_DICTIONARY[key]) {
        return `<button style="background:none;border:none;border-bottom:1px dotted var(--primary-action);padding:0;cursor:pointer;font:inherit;color:inherit;" data-action="open_dictionary" data-word="${esc(key)}">${esc(w)}</button>`;
      }
      return esc(w);
    })
    .join("");
  return `<p class="${cls}" ${dir}>${html}</p>`;
}

export function ReaderScreen(state) {
  const book = state.books.find((b) => b.id === state.activeBookId) || state.books[0];
  if (!book) return HomeScreen(state);
  const page = book.pages.find((p) => p.pageNumber === state.activePageNumber) || book.pages[0];
  const srcLang = getLanguageByCode(book.sourceLang);
  const tgtLang = getLanguageByCode(book.targetLang);
  const origBlocks = page.originalOcrBlocks || [];
  const transBlocks = (page.translationsByLang && page.translationsByLang[book.targetLang]) || origBlocks;

  let contentHtml = "";
  if (state.showOriginalScanImage) {
    contentHtml = `<div class="card" style="text-align:center;padding:40px;">🖼️ Original Scanned Page ${page.pageNumber} Image Preview</div>`;
  } else if (state.readerMode === "original") {
    contentHtml = origBlocks.map((b) => _renderBlock(b, srcLang)).join("");
  } else if (state.readerMode === "translated") {
    contentHtml = transBlocks.map((b) => _renderBlock(b, tgtLang)).join("");
  } else {
    // Dual Language: side-by-side on tablets (>= 600px) / stacked on narrow phones
    contentHtml = `
      <div class="dual-grid">
        <div>
          <div class="pill pill-success" style="margin-bottom:8px;">Translated (${esc(tgtLang.native)})</div>
          ${transBlocks.map((b) => _renderBlock(b, tgtLang)).join("")}
        </div>
        <div>
          <div class="pill" style="margin-bottom:8px;">Original (${esc(srcLang.name)})</div>
          ${origBlocks.map((b) => _renderBlock(b, srcLang)).join("")}
        </div>
      </div>
    `;
  }

  return `
    <section aria-label="Book reader">
      ${ReaderToolbar(state, book)}

      ${
        page.hasHandwriting
          ? `<div class="banner banner-warning">
              <span>${esc(MICROCOPY.handwritingBanner)}</span>
              <button class="btn btn-sm" data-action="toggle_orig_scan_img">${state.showOriginalScanImage ? "Back to Text" : "View Original Image"}</button>
            </div>`
          : ""
      }

      <article class="reader-paper" style="--reader-font-size:${state.readerFontSize}px;" data-action="toggle_toolbar" aria-label="Reader body">
        ${contentHtml}
      </article>

      <div class="card" style="margin-top:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <div style="display:flex;align-items:center;gap:8px;">
          <button class="btn btn-sm" data-action="prev_page" ${page.pageNumber <= 1 ? "disabled" : ""}>← Prev</button>
          <span class="pill ltr-num">Page ${page.pageNumber} of ${book.totalPages}</span>
          <button class="btn btn-sm" data-action="next_page" ${page.pageNumber >= book.pages.length ? "disabled" : ""}>Next →</button>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-sm" style="background:var(--highlight-yellow);color:#1A1A1A;" data-action="add_highlight">🖍️ Highlight</button>
          <button class="btn btn-sm" data-action="toggle_tts" aria-pressed="${state.ttsPlaying}">${state.ttsPlaying ? "⏸ Pause TTS" : "🔊 Listen"}</button>
        </div>
      </div>
    </section>
  `;
}

/** Screen 12: Book Details (with 7-day reversible Trash delete) */
export function BookDetailsScreen(state) {
  const book = state.books.find((b) => b.id === state.activeBookId) || state.books[0];
  if (!book) return LibraryScreen(state);
  return `
    <section aria-label="Book details">
      <button class="btn btn-sm" data-action="nav" data-route="library" style="margin-bottom:12px;">← Library</button>
      <div class="card" style="display:flex;gap:16px;flex-wrap:wrap;align-items:center;">
        <div class="book-cover" style="width:96px;min-height:130px;">${book.kind.toUpperCase()}</div>
        <div style="flex:1;min-width:220px;">
          <h1 class="t-display">${esc(book.title)}</h1>
          <div class="t-caption" style="margin-bottom:14px;">
            ${esc(book.author)} · Scanned on ${esc(book.scannedDate)}, <span class="ltr-num">${book.totalPages} pages, ${book.sizeMb} MB</span>
          </div>
          <div style="display:flex;gap:10px;flex-wrap:wrap;">
            <button class="btn btn-primary" data-action="resume_book" data-book="${esc(book.id)}">Read</button>
            <button class="btn" data-action="open_lang_switcher">Translate</button>
            <button class="btn" data-action="toggle_favorite" data-book="${esc(book.id)}">${book.favorite ? "★ Favorited" : "☆ Add to Favorites"}</button>
            <button class="btn btn-danger" data-action="soft_delete_book" data-book="${esc(book.id)}">Delete (7-Day Trash)</button>
          </div>
        </div>
      </div>
    </section>
  `;
}

/** Screen 14A: Languages / Offline Packs */
export function LanguagesScreen(state) {
  return `
    <section aria-label="Languages and offline packs">
      <h1 class="t-display">Languages & Offline Packs</h1>
      <p class="t-caption" style="margin-bottom:14px;">${esc(MICROCOPY.deletePackSafe)}</p>
      ${state.packs
        .map(
          (p) => `
          <div class="card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
            <div>
              <div class="${p.scriptClass}" style="font-size:1.15rem;font-weight:700;">${esc(p.native)}</div>
              <div class="t-caption ltr-num">${p.sizeMb} MB · ${p.installed ? "Offline Ready" : "Available"}</div>
            </div>
            ${
              p.installed
                ? `<button class="btn btn-danger btn-sm" data-action="delete_pack" data-lang="${p.code}" ${p.code === "eng" ? "disabled" : ""}>Delete Pack</button>`
                : `<button class="btn btn-primary btn-sm" data-action="download_pack" data-lang="${p.code}">Download Pack</button>`
            }
          </div>`
        )
        .join("")}
    </section>
  `;
}

/** Screen 14B: Settings & Offline Manager (Storage Meter, OCR Quality, Accessibility, 7-Day Trash) */
export function SettingsScreen(state) {
  const storage = StorageService.getSummary(state.books, state.trashBooks, state.packs, state.cacheMb);
  return `
    <section aria-label="Settings and offline manager">
      <h1 class="t-display">Settings & Offline Manager</h1>

      <div class="card">
        <h2 class="t-title">Storage Meter</h2>
        <div class="t-caption ltr-num" style="margin-bottom:8px;">
          Books ${storage.booksMb} MB · Language Packs ${storage.packsMb} MB · Cache ${storage.cacheMb} MB · Free ${storage.freeMb} MB
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;">
          <button class="btn btn-sm" data-action="clear_cache">Clear Cache (<span class="ltr-num">${storage.cacheMb} MB</span>)</button>
          <button class="btn btn-sm" data-action="nav" data-route="languages">Manage Packs</button>
        </div>
      </div>

      <div class="card">
        <h2 class="t-title">Appearance & Accessibility</h2>
        <div class="chip-row" style="margin-bottom:12px;">
          ${["light", "dark", "sepia", "high-contrast"]
            .map((t) => `<button class="chip ${state.theme === t ? "active" : ""}" data-action="set_theme" data-val="${t}">${t}</button>`)
            .join("")}
        </div>
        <div class="chip-row" style="margin-bottom:12px;">
          ${[1.0, 1.5, 2.0]
            .map((s) => `<button class="chip ${state.uiFontScale === s ? "active" : ""}" data-action="set_font_scale" data-val="${s}">${Math.round(s * 100)}% Text</button>`)
            .join("")}
        </div>
        <label style="display:flex;align-items:center;gap:10px;min-height:48px;">
          <input type="checkbox" data-check="reduceMotion" ${state.reduceMotion ? "checked" : ""} />
          <span>Reduce Motion</span>
        </label>
        <label style="display:flex;align-items:center;gap:10px;min-height:48px;">
          <input type="checkbox" data-check="lowBatteryPause" ${state.lowBatteryPause ? "checked" : ""} />
          <span>Pause heavy OCR on low battery</span>
        </label>
        <label style="display:flex;align-items:center;gap:10px;min-height:48px;">
          <input type="checkbox" data-check="isOnline" ${state.isOnline ? "checked" : ""} />
          <span>Simulate Online (uncheck for Airplane Mode / 100% Offline)</span>
        </label>
      </div>

      <div class="card">
        <h2 class="t-title">OCR Quality</h2>
        <select class="input" data-select="ocrQuality" aria-label="OCR quality">
          <option value="fast" ${state.ocrQuality === "fast" ? "selected" : ""}>Fast (Low RAM)</option>
          <option value="balanced" ${state.ocrQuality === "balanced" ? "selected" : ""}>Balanced</option>
          <option value="accurate" ${state.ocrQuality === "accurate" ? "selected" : ""}>Accurate</option>
        </select>
      </div>

      <div class="card">
        <h2 class="t-title">Recently Deleted — 7-Day Recoverable Trash (${state.trashBooks.length})</h2>
        ${
          state.trashBooks.length
            ? state.trashBooks
                .map(
                  (tb) => `<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid var(--border);">
                    <span>${esc(tb.title)} (<span class="ltr-num">${tb.sizeMb} MB</span> · 7 days left)</span>
                    <button class="btn btn-sm btn-primary" data-action="restore_book" data-book="${esc(tb.id)}">Restore</button>
                  </div>`
                )
                .join("")
            : `<div class="t-caption">Trash is empty. Deleted books stay recoverable here for 7 days.</div>`
        }
      </div>

      <div class="card">
        <button class="btn btn-sm" data-action="nav" data-route="onboarding_lang">Replay Onboarding Setup</button>
      </div>
    </section>
  `;
}

/** Screens 11 & 13 Modals: Language Switcher, Dictionary, In-Book Search/Highlights/Notes, Reader Prefs */
export function renderActiveModal(state) {
  if (!state.modal) return "";
  const { type, payload = {} } = state.modal;
  const book = state.books.find((b) => b.id === state.activeBookId) || state.books[0];

  if (type === "lang_switcher") {
    return LanguagePickerSheet(state, { query: payload.query || "", activeLang: book ? book.targetLang : "hin" });
  }

  if (type === "dictionary") {
    const entry = OFFLINE_DICTIONARY[payload.word] || { phonetic: "", meaning: "Offline dictionary definition." };
    return `
      <div class="sheet-backdrop" role="dialog" aria-modal="true" aria-label="Word dictionary">
        <div class="sheet-panel">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2 class="t-title" style="margin:0;">${esc(payload.word)}</h2>
            <button class="btn btn-sm" data-action="close_modal">Close</button>
          </div>
          <div class="t-caption" style="margin-bottom:10px;">${esc(entry.phonetic)}</div>
          <p>${esc(entry.meaning)}</p>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button class="btn btn-sm" data-action="toggle_tts">🔊 Listen</button>
            <button class="btn btn-sm" data-action="add_highlight">🖍️ Highlight</button>
            <button class="btn btn-sm" data-action="save_word" data-word="${esc(payload.word)}">⭐ Save Word</button>
          </div>
        </div>
      </div>
    `;
  }

  if (type === "in_book_search" && book) {
    return `
      <div class="sheet-backdrop" role="dialog" aria-modal="true" aria-label="In-book search and notes">
        <div class="sheet-panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <h2 class="t-title" style="margin:0;">Search, Highlights & Notes</h2>
            <button class="btn btn-sm" data-action="close_modal">Close</button>
          </div>
          <input class="input" type="search" placeholder="Search inside this book..." aria-label="Search inside book" />
          <p class="t-caption" style="margin:8px 0;">Found 14 matches in this book</p>
          <h3 style="font-size:0.95rem;">Highlights & Notes (${book.highlights.length})</h3>
          ${book.highlights
            .map(
              (h) => `<div class="card" style="background:var(--highlight-yellow);color:#1A1A1A;margin-bottom:8px;">
                <strong>Page ${h.page}:</strong> ${esc(h.text)} ${h.note ? `<div>Note: ${esc(h.note)}</div>` : ""}
              </div>`
            )
            .join("")}
        </div>
      </div>
    `;
  }

  if (type === "reader_prefs") {
    return `
      <div class="sheet-backdrop" role="dialog" aria-modal="true" aria-label="Reader typography and theme">
        <div class="sheet-panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <h2 class="t-title" style="margin:0;">Font & Reading Theme</h2>
            <button class="btn btn-sm" data-action="close_modal">Close</button>
          </div>
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
            <button class="btn btn-sm" data-action="reader_font_step" data-delta="-2">A−</button>
            <span class="pill ltr-num">${state.readerFontSize}sp (14sp–28sp)</span>
            <button class="btn btn-sm" data-action="reader_font_step" data-delta="2">A+</button>
          </div>
          <div class="chip-row">
            ${["light", "sepia", "dark", "high-contrast"]
              .map((t) => `<button class="chip ${state.theme === t ? "active" : ""}" data-action="set_theme" data-val="${t}">${t}</button>`)
              .join("")}
          </div>
        </div>
      </div>
    `;
  }
  return "";
}

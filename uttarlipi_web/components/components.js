/**
 * UTTARLIPI Reusable Accessible, RTL-Safe Component Library (8 Core Components)
 * 1. UttarlipiBottomNav (5 items + 56dp center Scan FAB)
 * 2. LanguagePickerItem / LanguagePickerSheet
 * 3. ScannerOverlay (4 corner guides, quality badges, 1.2s auto-capture, 72dp shutter)
 * 4. ProcessingProgressCard (Cancel + Pause always visible)
 * 5. ReaderToolbar (auto-hide after 3s, LTR page numbers)
 * 6. BookThumbnailCard
 * 7. EmptyStateView
 * 8. ErrorStateView
 */

import { getLanguageByCode, MICROCOPY } from "../services/catalog.js";

export function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/** 1. UttarlipiBottomNav — 5 items with 56dp Center Scan FAB */
export function UttarlipiBottomNav(state) {
  const navItems = [
    { route: "home", icon: "🏠", label: "Home", fab: false },
    { route: "library", icon: "📚", label: "Library", fab: false },
    { route: "scan", icon: "📷", label: "Scan", fab: true },
    { route: "languages", icon: "🌐", label: "Languages", fab: false },
    { route: "settings", icon: "⚙️", label: "Settings", fab: false },
  ];
  return `
    <nav class="uttarlipi-nav" aria-label="Main navigation">
      <div class="brand-hdr">
        <div class="brand-mark" aria-hidden="true">उ</div>
        <div>
          <div style="font-weight:800;letter-spacing:0.04em;">UTTARLIPI</div>
          <div class="t-caption">Offline Multilingual Reader</div>
        </div>
      </div>
      ${navItems
        .map(
          (it) => `
          <button
            class="nav-item ${it.fab ? "nav-fab" : ""}"
            data-action="nav"
            data-route="${it.route}"
            aria-current="${state.route === it.route ? "page" : "false"}"
            aria-label="${esc(it.label)}"
          >
            <span aria-hidden="true" style="font-size:1.25rem;">${it.icon}</span>
            <span>${esc(it.label)}</span>
          </button>`
        )
        .join("")}
    </nav>
  `;
}

/** 2. LanguagePickerItem & LanguagePickerSheet */
export function LanguagePickerItem(pack, { selected = false, selectAction = "select_reader_lang" } = {}) {
  const parts = pack.native.split(" ");
  const nativeScript = parts[0];
  const leftMb = Math.max(0, Math.round(pack.sizeMb * (1 - (pack.progress || 0) / 100)));
  return `
    <div class="card" style="display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:8px;">
      <div>
        <div class="${pack.scriptClass}" style="font-size:1.15rem;font-weight:700;">${esc(nativeScript)}</div>
        <div class="t-caption">
          ${esc(pack.name)} · <span class="ltr-num">${pack.sizeMb} MB</span>${pack.rtl ? " · RTL" : ""}
        </div>
        ${
          pack.downloading
            ? `<div class="t-caption" style="color:var(--primary-action);margin-top:4px;">${esc(MICROCOPY.packDownloading(pack.name, pack.progress, leftMb))}</div>`
            : ""
        }
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        ${
          selected
            ? `<span class="pill pill-success">✓ Selected</span>`
            : pack.installed
            ? `<button class="btn btn-primary btn-sm" data-action="${selectAction}" data-lang="${pack.code}" aria-label="Switch to ${esc(pack.name)}">Select</button>`
            : pack.downloading
            ? `<button class="btn btn-sm" data-action="pause_pack" data-lang="${pack.code}">Pause</button>`
            : `<button class="btn btn-sm" data-action="download_pack" data-lang="${pack.code}">Download Pack (<span class="ltr-num">${pack.sizeMb} MB</span>)</button>`
        }
      </div>
    </div>
  `;
}

export function LanguagePickerSheet(state, { query = "", activeLang = "hin" } = {}) {
  const q = (query || "").trim().toLowerCase();
  const filtered = state.packs.filter(
    (p) => !q || p.name.toLowerCase().includes(q) || p.native.toLowerCase().includes(q) || p.code.includes(q)
  );
  const installed = filtered.filter((p) => p.installed);
  const available = filtered.filter((p) => !p.installed);

  return `
    <div class="sheet-backdrop" role="dialog" aria-modal="true" aria-label="Language switcher">
      <div class="sheet-panel">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h2 class="t-title" style="margin:0;">Switch Reading Language</h2>
          <button class="btn btn-sm" data-action="close_modal" aria-label="Close language switcher">Close</button>
        </div>
        <p class="t-caption" style="margin:0 0 12px;">${esc(MICROCOPY.readerSwitchHint)}</p>
        <input class="input" type="search" placeholder="Search language..." value="${esc(query)}" data-input="lang_search" aria-label="Search languages" />

        <h3 style="margin:16px 0 4px;font-size:0.9rem;color:var(--text-secondary);">Installed (Offline Ready)</h3>
        ${installed.map((p) => LanguagePickerItem(p, { selected: p.code === activeLang })).join("")}

        <h3 style="margin:18px 0 4px;font-size:0.9rem;color:var(--text-secondary);">Available to Download</h3>
        ${available.map((p) => LanguagePickerItem(p, { selected: false })).join("")}
      </div>
    </div>
  `;
}

/** 3. ScannerOverlay */
export function ScannerOverlay(state) {
  const badgeMap = {
    good: { cls: "pill-success", text: "Good frame — Auto-capture in 1.2s" },
    dark: { cls: "pill-warning", text: MICROCOPY.scanLowLight },
    closer: { cls: "pill-warning", text: "Move Closer to the page" },
    steady: { cls: "pill-warning", text: "Hold Steady for sharp text" },
    glare: { cls: "pill-warning", text: "Glare Detected — tilt slightly" },
  };
  const badge = badgeMap[state.scannerQuality] || badgeMap.good;

  return `
    <div class="scanner-box" aria-label="Camera scanner viewfinder">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-sm" data-action="toggle_flash" aria-pressed="${state.scannerFlash}">${state.scannerFlash ? "🔦 Flash On" : "Turn On Flash"}</button>
          <button class="btn btn-sm" data-action="toggle_batch" aria-pressed="${state.scannerBatch}">${state.scannerBatch ? "📑 Batch (Up to 100p)" : "📄 Single"}</button>
          <button class="btn btn-sm" data-action="nav" data-route="import_pdf">🖼️ Gallery / PDF</button>
        </div>
        <button class="btn btn-sm" data-action="nav" data-route="home" aria-label="Close scanner">Close</button>
      </div>

      <div class="scanner-guides">
        <span class="pill ${badge.cls}" role="status">${esc(badge.text)}</span>
        <div style="margin-top:14px;font-size:1rem;font-weight:600;">Align page inside the 4 corner guides</div>
        <div style="font-size:0.85rem;opacity:0.85;margin-top:6px;">
          <span class="ltr-num">Page ${state.capturedPages.length} of 100</span> max batch · No live translation in camera
        </div>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div class="chip-row">
          <button class="btn btn-sm" data-action="set_scan_quality" data-val="good">Good Frame</button>
          <button class="btn btn-sm" data-action="set_scan_quality" data-val="dark">Low Light</button>
          <button class="btn btn-sm" data-action="set_scan_quality" data-val="glare">Glare</button>
        </div>
        <button class="shutter-btn" data-action="capture_page" aria-label="Capture page shutter">●</button>
        <button class="btn btn-primary" data-action="nav" data-route="scan_review">Review (<span class="ltr-num">${state.capturedPages.length}</span>)</button>
      </div>
    </div>
  `;
}

/** 4. ProcessingProgressCard (Always shows Cancel and Pause) */
export function ProcessingProgressCard(job) {
  const pct = Math.round((job.completedPages / Math.max(1, job.totalPages)) * 100);
  const failedCnt = (job.failedPages || []).length;
  return `
    <article class="card" aria-label="Processing ${esc(job.title)}">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div>
          <h3 class="t-title" style="margin:0;">${esc(job.title)}</h3>
          <div class="t-caption">
            <span class="ltr-num">OCR ${job.completedPages} of ${job.totalPages} pages</span> · Time left: <span class="ltr-num">${esc(job.timeLeft)}</span>
          </div>
        </div>
        <div class="t-display ltr-num" style="margin:0;color:var(--primary-action);">${pct}%</div>
      </div>

      <div class="progress-track" style="margin:12px 0;" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100">
        <div class="progress-fill" style="width:${pct}%"></div>
      </div>

      <p class="t-caption" style="margin:0 0 10px;">${esc(MICROCOPY.ocrProcessing(job.completedPages, job.totalPages))}</p>

      ${
        failedCnt > 0
          ? `<div class="banner banner-warning">
              <span>${esc(MICROCOPY.ocrPartialFail(failedCnt))} (Pages ${(job.failedPages || []).join(", ")})</span>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <button class="btn btn-sm" data-action="retry_failed_pages" data-job="${esc(job.id)}">Review Pages</button>
                <button class="btn btn-sm" data-action="skip_failed_pages" data-job="${esc(job.id)}">Skip</button>
                <button class="btn btn-sm" data-action="keep_original_image" data-job="${esc(job.id)}">Keep Original Image</button>
              </div>
            </div>`
          : ""
      }

      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary btn-sm" data-action="notify_when_done" data-job="${esc(job.id)}">Notify Me When Done</button>
        <button class="btn btn-sm" data-action="pause_job" data-job="${esc(job.id)}">${job.status === "paused" ? "Resume" : "Pause"}</button>
        <button class="btn btn-danger btn-sm" data-action="cancel_job" data-job="${esc(job.id)}">Cancel</button>
        ${job.status === "done" ? `<button class="btn btn-primary btn-sm" data-action="nav" data-route="reader">View Book</button>` : ""}
      </div>
    </article>
  `;
}

/** 5. ReaderToolbar (Auto-hides after 3s, toggles on center tap) */
export function ReaderToolbar(state, book) {
  const tgt = getLanguageByCode(book.targetLang);
  return `
    <div class="card reader-toolbar ${state.toolbarVisible ? "" : "hidden-bar"}" aria-label="Reader top toolbar">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-sm" data-action="nav" data-route="library" aria-label="Back to library">← Back</button>
          <strong>${esc(book.title)}</strong>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" data-action="open_lang_switcher" aria-label="Switch reading language">🌐 ${esc(tgt.native)} ▾</button>
          <button class="btn btn-sm" data-action="open_reader_prefs" aria-label="Font and theme settings">Aa Font</button>
          <button class="btn btn-sm" data-action="open_in_book_search" aria-label="Search, highlights and notes">🔍 More</button>
        </div>
      </div>
      <div class="chip-row" style="margin-top:10px;">
        <button class="chip ${state.readerMode === "translated" ? "active" : ""}" data-action="set_reader_mode" data-mode="translated">Translated</button>
        <button class="chip ${state.readerMode === "original" ? "active" : ""}" data-action="set_reader_mode" data-mode="original">Original</button>
        <button class="chip ${state.readerMode === "dual" ? "active" : ""}" data-action="set_reader_mode" data-mode="dual">Dual Language</button>
        <span class="pill pill-success">Offline - ${esc(tgt.name)} Pack Installed</span>
      </div>
    </div>
  `;
}

/** 6. BookThumbnailCard */
export function BookThumbnailCard(book) {
  const tgt = getLanguageByCode(book.targetLang);
  const pct = Math.round((book.currentPage / Math.max(1, book.totalPages)) * 100);
  return `
    <article class="card book-card" data-action="open_book_details" data-book="${esc(book.id)}" tabindex="0" aria-label="${esc(book.title)} by ${esc(book.author)}">
      <div class="book-cover" aria-hidden="true">
        <div>${book.kind === "pdf" ? "PDF" : "SCAN"}</div>
        <div class="t-caption ltr-num">${book.totalPages}p</div>
      </div>
      <div style="flex:1;min-width:0;">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
          <strong style="font-size:1rem;">${esc(book.title)}</strong>
          <span class="pill">${esc(tgt.name)}</span>
        </div>
        <div class="t-caption" style="margin:4px 0;">
          ${esc(book.author)} · <span class="ltr-num">${book.totalPages} pages · ${book.sizeMb} MB</span>
        </div>
        <div class="progress-track" style="margin:8px 0 4px;">
          <div class="progress-fill" style="width:${pct}%"></div>
        </div>
        <div class="t-caption ltr-num">Page ${book.currentPage} of ${book.totalPages} (${pct}%)</div>
      </div>
    </article>
  `;
}

/** 7. EmptyStateView */
export function EmptyStateView({ icon = "📚", title, description, ctaLabel, ctaAction, ctaRoute = "" }) {
  return `
    <div class="card" style="text-align:center;padding:32px 16px;">
      <div style="font-size:2.4rem;margin-bottom:8px;" aria-hidden="true">${icon}</div>
      <h2 class="t-title">${esc(title)}</h2>
      <p style="color:var(--text-secondary);max-width:440px;margin:0 auto 16px;">${esc(description)}</p>
      <button class="btn btn-primary" data-action="${ctaAction}" data-route="${ctaRoute}">${esc(ctaLabel)}</button>
    </div>
  `;
}

/** 8. ErrorStateView */
export function ErrorStateView({ title = "Action Needed", whatHappened = MICROCOPY.generalError, ctaLabel = "Try Again", ctaAction = "nav", ctaRoute = "home" }) {
  return `
    <div class="card" style="border-color:var(--error);text-align:center;padding:24px 16px;">
      <div style="font-size:2rem;margin-bottom:8px;" aria-hidden="true">⚠️</div>
      <h2 class="t-title" style="color:var(--error);">${esc(title)}</h2>
      <p style="color:var(--text-secondary);max-width:440px;margin:0 auto 16px;">${esc(whatHappened)}</p>
      <button class="btn btn-primary" data-action="${ctaAction}" data-route="${ctaRoute}">${esc(ctaLabel)}</button>
    </div>
  `;
}

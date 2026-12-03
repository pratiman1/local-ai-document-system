/**
 * UTTARLIPI Main Web App Controller (14 Screens, 3s Reader Toolbar Auto-Hide, RTL & Live Announcements)
 */

import { getLanguageByCode, MICROCOPY } from "./services/catalog.js";
import { BookRepository, PackManager, StorageService, TranslationEngine } from "./services/offlineServices.js";
import { getState, setState, subscribe } from "./services/stateStore.js";
import { esc, UttarlipiBottomNav } from "./components/components.js";
import {
  BookDetailsScreen,
  HomeScreen,
  ImportPdfScreen,
  LanguagesScreen,
  LibraryScreen,
  OnboardingLanguageScreen,
  OnboardingPacksScreen,
  ProcessingOcrScreen,
  ReaderScreen,
  renderActiveModal,
  ScannerCameraScreen,
  ScanReviewScreen,
  SettingsScreen,
} from "./screens/screens.js";

let _toast = "";
let _toolbarTimer = null;

function announce(msg) {
  _toast = msg;
  setState({ liveAnnouncement: msg });
  setTimeout(() => {
    if (_toast === msg) {
      _toast = "";
      render();
    }
  }, 4000);
}

function scheduleToolbarAutoHide() {
  if (_toolbarTimer) clearTimeout(_toolbarTimer);
  const st = getState();
  if (st.route === "reader" && st.toolbarVisible) {
    _toolbarTimer = setTimeout(() => {
      if (getState().route === "reader") setState({ toolbarVisible: false });
    }, 3000);
  }
}

function renderScreen(state) {
  switch (state.route) {
    case "onboarding_lang": return OnboardingLanguageScreen(state);
    case "onboarding_packs": return OnboardingPacksScreen(state);
    case "library": return LibraryScreen(state);
    case "scan": return ScannerCameraScreen(state);
    case "scan_review": return ScanReviewScreen(state);
    case "import_pdf": return ImportPdfScreen(state);
    case "processing": return ProcessingOcrScreen(state);
    case "reader": return ReaderScreen(state);
    case "book_details": return BookDetailsScreen(state);
    case "languages": return LanguagesScreen(state);
    case "settings": return SettingsScreen(state);
    case "home":
    default:
      return HomeScreen(state);
  }
}

export function render() {
  const root = document.getElementById("app");
  if (!root) return;
  const state = getState();

  document.documentElement.setAttribute("data-theme", state.theme);
  document.documentElement.setAttribute("data-reduce-motion", String(Boolean(state.reduceMotion)));
  document.documentElement.style.setProperty("--ui-font-scale", String(state.uiFontScale || 1));

  const activeBook = state.books.find((b) => b.id === state.activeBookId);
  const tgtLang = activeBook ? getLanguageByCode(activeBook.targetLang) : null;
  const isRtl = state.route === "reader" && tgtLang && tgtLang.rtl && state.readerMode === "translated";
  document.documentElement.setAttribute("dir", isRtl ? "rtl" : "ltr");

  root.innerHTML = `
    <div class="sr-only" aria-live="polite">${esc(state.liveAnnouncement)}</div>
    <div class="app-shell">
      ${UttarlipiBottomNav(state)}
      <main id="main-content" class="app-main">
        ${!state.isOnline ? `<div class="banner banner-success" role="status">✈️ Offline Mode Active — All downloaded books & installed language packs work normally.</div>` : ""}
        ${_toast ? `<div class="banner banner-success" role="status">${esc(_toast)}</div>` : ""}
        ${renderScreen(state)}
      </main>
    </div>
    ${renderActiveModal(state)}
  `;
}

function handleAction(el) {
  const action = el.getAttribute("data-action");
  const state = getState();

  if (action === "nav") {
    const r = el.getAttribute("data-route");
    setState({ route: r, modal: null, toolbarVisible: true });
    if (r === "reader") scheduleToolbarAutoHide();
    return;
  }
  if (action === "set_read_in") { setState({ readInLang: el.getAttribute("data-lang") }); return; }
  if (action === "toggle_scan_in") {
    const c = el.getAttribute("data-lang");
    const has = state.scanInLangs.includes(c);
    setState({ scanInLangs: has ? state.scanInLangs.filter((x) => x !== c) : [...state.scanInLangs, c].slice(0, 2) });
    return;
  }
  if (action === "download_onboarding_packs") {
    setState({
      packs: state.packs.map((p) => (p.code === state.readInLang ? { ...p, installed: true, progress: 100 } : p)),
      route: "home",
    });
    announce("Offline language pack downloaded.");
    return;
  }
  if (action === "open_book_details") { setState({ activeBookId: el.getAttribute("data-book"), route: "book_details" }); return; }
  if (action === "resume_book") {
    setState({ activeBookId: el.getAttribute("data-book"), activePageNumber: 1, route: "reader", toolbarVisible: true, modal: null });
    scheduleToolbarAutoHide();
    return;
  }
  if (action === "toggle_favorite") {
    const id = el.getAttribute("data-book");
    setState({ books: state.books.map((b) => (b.id === id ? { ...b, favorite: !b.favorite } : b)) });
    return;
  }
  if (action === "soft_delete_book") {
    const res = BookRepository.softDeleteBook(state.books, state.trashBooks, el.getAttribute("data-book"));
    setState({ ...res, route: "library" });
    announce("Moved to 7-day recoverable Trash.");
    return;
  }
  if (action === "restore_book") {
    const res = BookRepository.restoreBook(state.books, state.trashBooks, el.getAttribute("data-book"));
    setState(res);
    announce("Book restored from Trash.");
    return;
  }
  if (action === "set_library_filter") { setState({ libraryFilter: el.getAttribute("data-filter") }); return; }
  if (action === "clear_library_search") { setState({ libraryQuery: "", libraryFilter: "all" }); return; }
  if (action === "toggle_library_view") { setState({ libraryView: state.libraryView === "grid" ? "list" : "grid" }); return; }
  if (action === "grant_camera") { setState({ cameraPermGranted: true }); return; }
  if (action === "toggle_flash") { setState({ scannerFlash: !state.scannerFlash }); return; }
  if (action === "toggle_batch") { setState({ scannerBatch: !state.scannerBatch }); return; }
  if (action === "set_scan_quality") { setState({ scannerQuality: el.getAttribute("data-val") }); return; }
  if (action === "capture_page") {
    const next = state.capturedPages.length + 1;
    setState({ capturedPages: [...state.capturedPages, { id: `cp_${Date.now()}`, pageNumber: next, rotation: 0, enhanced: true, blurry: false }] });
    announce(`Captured page ${next}.`);
    return;
  }
  if (action === "toggle_enhance_page") {
    const id = el.getAttribute("data-id");
    setState({ capturedPages: state.capturedPages.map((p) => (p.id === id ? { ...p, enhanced: !p.enhanced } : p)) });
    return;
  }
  if (action === "rotate_page") {
    const id = el.getAttribute("data-id");
    setState({ capturedPages: state.capturedPages.map((p) => (p.id === id ? { ...p, rotation: (p.rotation + 90) % 360 } : p)) });
    return;
  }
  if (action === "retake_page") {
    const id = el.getAttribute("data-id");
    setState({ capturedPages: state.capturedPages.filter((p) => p.id !== id) });
    return;
  }
  if (action === "finish_scan_batch" || action === "start_pdf_import") {
    const job = {
      id: `job_${Date.now()}`,
      title: action === "start_pdf_import" ? "Classical_Archive_Vol1.pdf" : `Scanned_Book_${state.capturedPages.length}p`,
      sourceLang: state.scanInLangs[0] || "eng",
      targetLang: state.readInLang,
      totalPages: Math.max(3, state.capturedPages.length),
      completedPages: Math.max(3, state.capturedPages.length),
      failedPages: [],
      timeLeft: "0s",
      status: "done",
    };
    setState({ jobs: [job, ...state.jobs], route: "processing" });
    announce("OCR 100% complete.");
    return;
  }
  if (action === "retry_failed_pages" || action === "skip_failed_pages" || action === "keep_original_image") {
    const jid = el.getAttribute("data-job");
    setState({ jobs: state.jobs.map((j) => (j.id === jid ? { ...j, completedPages: j.totalPages, failedPages: [], status: "done", timeLeft: "0s" } : j)) });
    announce("All pages resolved and ready to read.");
    return;
  }
  if (action === "pause_job") {
    const jid = el.getAttribute("data-job");
    setState({ jobs: state.jobs.map((j) => (j.id === jid ? { ...j, status: j.status === "paused" ? "loading" : "paused" } : j)) });
    return;
  }
  if (action === "cancel_job") {
    const jid = el.getAttribute("data-job");
    setState({ jobs: state.jobs.filter((j) => j.id !== jid) });
    return;
  }
  if (action === "notify_when_done") { announce("We will notify you when OCR finishes in background."); return; }
  if (action === "toggle_toolbar") { setState({ toolbarVisible: !state.toolbarVisible }); scheduleToolbarAutoHide(); return; }
  if (action === "set_reader_mode") { setState({ readerMode: el.getAttribute("data-mode") }); return; }
  if (action === "toggle_orig_scan_img") { setState({ showOriginalScanImage: !state.showOriginalScanImage }); return; }
  if (action === "prev_page") { setState({ activePageNumber: Math.max(1, state.activePageNumber - 1) }); return; }
  if (action === "next_page") {
    const b = state.books.find((x) => x.id === state.activeBookId);
    setState({ activePageNumber: Math.min(b ? b.pages.length : 1, state.activePageNumber + 1) });
    return;
  }
  if (action === "reader_font_step") {
    const next = Math.max(14, Math.min(28, state.readerFontSize + Number(el.getAttribute("data-delta") || 0)));
    setState({ readerFontSize: next });
    return;
  }
  if (action === "set_theme") { setState({ theme: el.getAttribute("data-val") }); return; }
  if (action === "set_font_scale") { setState({ uiFontScale: Number(el.getAttribute("data-val") || 1) }); return; }
  if (action === "open_lang_switcher") { setState({ modal: { type: "lang_switcher", payload: { query: "" } } }); return; }
  if (action === "open_reader_prefs") { setState({ modal: { type: "reader_prefs", payload: {} } }); return; }
  if (action === "open_in_book_search") { setState({ modal: { type: "in_book_search", payload: {} } }); return; }
  if (action === "open_dictionary") { setState({ modal: { type: "dictionary", payload: { word: el.getAttribute("data-word") } } }); return; }
  if (action === "select_reader_lang") {
    const code = el.getAttribute("data-lang");
    const installed = state.packs.filter((p) => p.installed).map((p) => p.code);
    const activeBook = state.books.find((b) => b.id === state.activeBookId);
    const page0 = activeBook?.pages[0];
    const res = TranslationEngine.translateFromStoredOcr(page0?.originalOcrBlocks || [], code, installed);
    if (!res.ok) { announce(res.message); return; }
    setState({
      books: state.books.map((b) => (b.id === state.activeBookId ? { ...b, targetLang: code } : b)),
      modal: null,
    });
    announce(`Switched language to ${getLanguageByCode(code).name} using saved OCR text.`);
    return;
  }
  if (action === "download_pack") {
    const code = el.getAttribute("data-lang");
    const pack = state.packs.find((p) => p.code === code);
    const st = StorageService.getSummary(state.books, state.trashBooks, state.packs, state.cacheMb);
    const check = PackManager.canDownload(pack, { isOnline: state.isOnline, wifiOnly: state.wifiOnly, freeMb: st.freeMb });
    if (!check.ok) { announce(check.message); return; }
    setState({ packs: state.packs.map((p) => (p.code === code ? { ...p, installed: true, downloading: false, progress: 100 } : p)) });
    announce(`${pack.name} pack installed (${pack.sizeMb} MB).`);
    return;
  }
  if (action === "delete_pack") {
    const code = el.getAttribute("data-lang");
    setState({ packs: state.packs.map((p) => (p.code === code ? { ...p, installed: false, progress: 0 } : p)) });
    announce(MICROCOPY.deletePackSafe);
    return;
  }
  if (action === "clear_cache") {
    const freed = state.cacheMb;
    setState({ cacheMb: 0 });
    announce(MICROCOPY.clearCacheDone(freed));
    return;
  }
  if (action === "add_highlight") {
    setState({
      books: state.books.map((b) =>
        b.id === state.activeBookId
          ? { ...b, highlights: [...b.highlights, { id: `hl_${Date.now()}`, page: state.activePageNumber, color: "yellow", text: `Highlighted passage on Page ${state.activePageNumber}`, note: "" }] }
          : b
      ),
    });
    announce("Highlight saved offline.");
    return;
  }
  if (action === "toggle_tts") { setState({ ttsPlaying: !state.ttsPlaying }); return; }
  if (action === "save_word") { announce(`Saved "${el.getAttribute("data-word")}" offline.`); return; }
  if (action === "close_modal") { setState({ modal: null }); }
}

document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-action]");
  if (el) handleAction(el);
});
document.addEventListener("input", (e) => {
  const key = e.target.getAttribute("data-input");
  if (key === "library_query") setState({ libraryQuery: e.target.value });
  if (key === "lang_search") setState({ modal: { type: "lang_switcher", payload: { query: e.target.value } } });
});
document.addEventListener("change", (e) => {
  const sel = e.target.getAttribute("data-select");
  if (sel) setState({ [sel]: e.target.value });
  const chk = e.target.getAttribute("data-check");
  if (chk) setState({ [chk]: Boolean(e.target.checked) });
});

subscribe(render);
if (typeof window !== "undefined") {
  window.addEventListener("DOMContentLoaded", () => {
    render();
    if ("serviceWorker" in navigator) navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}

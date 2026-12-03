/**
 * UTTARLIPI Language Catalog (9 Languages, Native Script + English Name, RTL Metadata)
 * & Exact Specification Microcopy Matrix
 */

export const LANGUAGES = [
  { code: "eng", name: "English", native: "English", scriptClass: "script-eng", rtl: false, sizeMb: 45, installed: true, downloading: false, progress: 100 },
  { code: "hin", name: "Hindi", native: "हिन्दी Hindi", scriptClass: "script-hin", rtl: false, sizeMb: 182, installed: true, downloading: false, progress: 100 },
  { code: "tam", name: "Tamil", native: "தமிழ் Tamil", scriptClass: "script-tam", rtl: false, sizeMb: 164, installed: false, downloading: false, progress: 0 },
  { code: "ben", name: "Bengali", native: "বাংলা Bengali", scriptClass: "script-ben", rtl: false, sizeMb: 158, installed: false, downloading: false, progress: 0 },
  { code: "spa", name: "Spanish", native: "Español Spanish", scriptClass: "script-spa", rtl: false, sizeMb: 120, installed: false, downloading: false, progress: 0 },
  { code: "fra", name: "French", native: "Français French", scriptClass: "script-fra", rtl: false, sizeMb: 124, installed: false, downloading: false, progress: 0 },
  { code: "ara", name: "Arabic", native: "العربية Arabic", scriptClass: "script-ara", rtl: true, sizeMb: 176, installed: true, downloading: false, progress: 100 },
  { code: "urd", name: "Urdu", native: "اردو Urdu", scriptClass: "script-urd", rtl: true, sizeMb: 188, installed: true, downloading: false, progress: 100 },
  { code: "zhs", name: "Chinese (Simplified)", native: "简体中文 Chinese (SC)", scriptClass: "script-zhs", rtl: false, sizeMb: 196, installed: false, downloading: false, progress: 0 },
  { code: "zht", name: "Chinese (Traditional)", native: "繁體中文 Chinese (TC)", scriptClass: "script-zht", rtl: false, sizeMb: 198, installed: false, downloading: false, progress: 0 },
];

export const MICROCOPY = {
  onboardingChooseHint: "You can change this anytime in Languages",
  onboardingOfflineHint: "Works fully offline after download",
  emptyHome: "No books yet. Scan your first page.",
  emptySearch: (q) => `No results for ${q}.`,
  packDownloading: (lang, pct, leftMb) => `Downloading ${lang} Pack ${pct} percent, ${leftMb} MB left.`,
  downloadFailed: "Download paused. Check storage.",
  scanLowLight: "Too dark. Move to brighter light or turn on flash.",
  cameraPrivacy: "Camera is used only to scan pages. Photos stay on your device",
  blurryReview: "This page looks blurry. Retake or Keep Anyway",
  largePdfNotice: (mb) => `This PDF is large, ${mb} MB. It may take a few minutes`,
  ocrProcessing: (done, total) => `OCR ${done} of ${total} pages. You can leave, we will finish in background.`,
  ocrPartialFail: (n) => `${n} pages need attention.`,
  readerMissingPack: (lang, mb) => `${lang} pack not installed, ${mb} MB.`,
  readerSwitchHint: "Switching does not re-scan. It uses saved text",
  handwritingBanner: "Handwriting may translate with errors",
  storageAlmostFull: (freeMb) => `Storage almost full. Free ${freeMb} MB.`,
  deletePackSafe: "Deleting a pack does not delete your books",
  clearCacheDone: (mb) => `Freed ${mb} MB, keeps books and packs`,
  generalError: "Something went wrong. Your book is saved.",
};

export const OFFLINE_DICTIONARY = {
  manuscript: { phonetic: "/ˈmæn.jʊ.skrɪpt/", meaning: "A book or document written by hand.", hin: "पांडुलिपि", ara: "مخطوطة", urd: "مخطوطہ" },
  heritage: { phonetic: "/ˈher.ɪ.tɪdʒ/", meaning: "Traditions and literary works passed down across generations.", hin: "विरासत", ara: "تراث", urd: "ورثہ" },
  archive: { phonetic: "/ˈɑːr.kaɪv/", meaning: "A collection of historical documents and records.", hin: "अभिलेखागार", ara: "أرشيف", urd: "آرکائیو" },
};

export function getLanguageByCode(code) {
  return LANGUAGES.find((l) => l.code === code) || LANGUAGES[0];
}

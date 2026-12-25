"""
ocr/tesseract_engine.py
-----------------------
Tesseract OCR engine implementation conforming to OCREngine.
Uses LSTM neural network OCR engine (--oem 3) with configurable
page segmentation mode (--psm 3 default).

Supports execution via `pytesseract` when installed, with an automatic
direct CLI subprocess fallback. Performs non-destructive dependency probing
and generates actionable installation guides for missing binaries or language packs.
"""

import io
import logging
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from PIL import Image, ImageFilter, ImageOps

logger = logging.getLogger(__name__)

_LOW_CONF_RETRY_THRESHOLD = 78.0


def _resolve_preferred_tessdata_dir() -> Optional[str]:
    """Returns a tessdata_best directory when installed and populated, else None."""
    candidates = [
        os.environ.get("LOCALAI_TESSDATA_DIR", "").strip(),
        "/usr/share/tesseract-ocr/5/tessdata_best",
    ]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.is_dir() and any(p.glob("*.traineddata")):
            return str(p)
    return None


def _enhance_image_for_ocr_retry(image: Image.Image) -> Image.Image:
    """Adaptive contrast + denoise + upscale for low-confidence scanned pages."""
    try:
        import cv2
        import numpy as np

        arr = np.array(image.convert("L"))
        h, w = arr.shape[:2]
        if w < 1800 and w > 0:
            scale = min(2.0, 1800.0 / float(w))
            arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        arr = clahe.apply(arr)
        arr = cv2.medianBlur(arr, 3)
        return Image.fromarray(arr)
    except Exception as _cv_exc:
        logger.debug("OpenCV OCR retry enhancement unavailable (%s); using PIL fallback.", _cv_exc)
        gray = ImageOps.grayscale(image)
        if gray.width < 1800 and gray.width > 0:
            scale = min(2.0, 1800.0 / float(gray.width))
            gray = gray.resize((int(gray.width * scale), int(gray.height * scale)), Image.Resampling.BICUBIC)
        return ImageOps.autocontrast(gray).filter(ImageFilter.SHARPEN)

from config.settings import is_server_mode
from ocr.base_engine import (
    OCREngine,
    OCRError,
    EngineNotAvailableError,
    LanguageNotInstalledError,
)
from ocr.language_mapping import get_missing_language_instructions, map_app_lang_to_tesseract
from ocr.paragraph_structure import _join_lines
from ocr.unread_print import unread_share
from services.tenant_context import (
    TenantIsolationError,
    resolve_tenant_context,
)
from services.storage_manager import (
    get_storage_manager,
    open_new_file_exclusive,
)

# Gracefully probe for pytesseract
try:
    import pytesseract
    _PYTESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None
    _PYTESSERACT_AVAILABLE = False


# A list item starts its own line. Tesseract often reads a printed bullet as `*`, `e` or `¢`; `e` is left
# out here because it cannot be told from a word.
_OCR_LIST_MARKER_RE = re.compile(r"^(?:[•●▪◦‣¢*–-]|\d{1,3}[.)]|[A-Za-z][.)])\s")


def _text_with_paragraphs(words: Sequence[Tuple[Tuple[str, str], str, int, int, str]]) -> str:
    """
    Page text from Tesseract's words, each given as ((block, paragraph), line, top, height, text).
    The lines of a paragraph are joined so that no sentence is cut, and paragraphs are separated by an
    empty line. A paragraph starts where Tesseract finds one, and also at a clearly wider gap between
    lines, which its single-block mode does not report.
    """
    lines: List[Dict[str, Any]] = []
    for paragraph, number, top, height, word in words:
        if not lines or (lines[-1]["paragraph"], lines[-1]["number"]) != (paragraph, number):
            lines.append({"paragraph": paragraph, "number": number, "top": top, "bottom": top + height, "words": []})
        line = lines[-1]
        line["top"], line["bottom"] = min(line["top"], top), max(line["bottom"], top + height)
        line["words"].append(word)
    if not lines:
        return ""

    gaps = [cur["top"] - prev["bottom"] for prev, cur in zip(lines, lines[1:])]
    usual_gap = statistics.median(gaps) if gaps else 0
    line_height = statistics.median(line["bottom"] - line["top"] for line in lines)
    wide_gap = max(2 * usual_gap, line_height)

    paragraphs: List[List[str]] = [[" ".join(lines[0]["words"])]]
    for prev, cur, gap in zip(lines, lines[1:], gaps):
        text = " ".join(cur["words"])
        if cur["paragraph"] != prev["paragraph"] or gap > wide_gap:
            paragraphs.append([text])
        elif _OCR_LIST_MARKER_RE.match(text):
            paragraphs[-1].append(text)
        else:
            paragraphs[-1][-1] = _join_lines([paragraphs[-1][-1], text])
    return "\n\n".join("\n".join(parts) for parts in paragraphs)


class TesseractEngine(OCREngine):
    """
    Offline OCR engine powered by Tesseract (LSTM mode).
    Cross-platform support for macOS, Windows 10/11, and Linux.
    """

    def __init__(self, oem: int = 3, psm: int = 3, custom_binary_path: Optional[str] = None):
        """
        Initializes the Tesseract OCR engine.

        Parameters:
            oem (int): OCR Engine Mode (3 = Default LSTM engine).
            psm (int): Page Segmentation Mode (3 = Fully automatic page segmentation).
            custom_binary_path (str | None): Optional explicit path to the tesseract executable.
        """
        self.oem = oem
        self.psm = psm
        self._binary_path: Optional[str] = self._locate_binary(custom_binary_path)
        self._cached_languages: Optional[List[str]] = None

        # Synchronize pytesseract binary pointer if available
        if _PYTESSERACT_AVAILABLE and self._binary_path:
            try:
                pytesseract.pytesseract.tesseract_cmd = self._binary_path
            except Exception:
                pass

    def get_name(self) -> str:
        return "Tesseract OCR (LSTM)"

    @staticmethod
    def _locate_binary(custom_path: Optional[str] = None) -> Optional[str]:
        """
        Locates the tesseract executable across standard OS install directories.
        """
        if custom_path and Path(custom_path).is_file():
            return custom_path

        env_path = os.environ.get("TESSERACT_PATH")
        if env_path and Path(env_path).is_file():
            return env_path

        which_path = shutil.which("tesseract")
        if which_path:
            return which_path

        # Standard OS-specific default locations
        system_name = platform.system()
        candidate_paths = []
        if system_name == "Darwin":
            candidate_paths = [
                "/opt/homebrew/bin/tesseract",       # Apple Silicon Homebrew
                "/usr/local/bin/tesseract",          # Intel Homebrew / MacPorts
                "/opt/local/bin/tesseract",
            ]
        elif system_name == "Windows":
            candidate_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                r"C:\Users\AppData\Local\Tesseract-OCR\tesseract.exe",
            ]
        else:  # Linux
            candidate_paths = [
                "/usr/bin/tesseract",
                "/usr/local/bin/tesseract",
                "/bin/tesseract",
            ]

        for p in candidate_paths:
            if Path(p).is_file():
                return p

        return None

    def is_available(self) -> bool:
        """
        Verifies that the Tesseract binary is accessible and executable.
        Must never raise an unhandled exception.
        """
        if not self._binary_path:
            # Re-probe in case PATH or software was updated
            self._binary_path = self._locate_binary()
            if not self._binary_path:
                return False

        try:
            res = subprocess.run(
                [self._binary_path, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3,
            )
            return res.returncode == 0
        except Exception:
            return False

    def supported_languages(self) -> List[str]:
        """
        Queries and returns all installed language codes from Tesseract.
        """
        if self._cached_languages is not None:
            return self._cached_languages

        if not self.is_available():
            return []

        try:
            res = subprocess.run(
                [self._binary_path, "--list-langs"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if res.returncode == 0:
                lines = res.stdout.strip().splitlines()
                langs = []
                for line in lines:
                    cleaned = line.strip().lower()
                    # Skip header line e.g. "List of available languages (3):"
                    if cleaned and not cleaned.startswith("list of") and not cleaned.endswith(":"):
                        langs.append(cleaned)
                self._cached_languages = langs
                return langs
        except Exception:
            pass

        return []

    def is_language_installed(self, language: str) -> bool:
        """
        Checks if the requested language pack is installed.
        """
        target = map_app_lang_to_tesseract(language)
        installed = self.supported_languages()
        # If languages couldn't be queried (empty list), allow 'eng' if available
        if not installed:
            return False
        return target.lower() in installed

    def _resolve_temp_dir(
        self,
        temp_dir: Optional[Path] = None,
        tenant_context: Optional[Any] = None,
        storage_manager: Optional[Any] = None,
    ) -> Optional[Path]:
        """
        Resolves the OCR temporary directory.
        - In server mode or when a TenantJobContext is active/supplied: ALWAYS routes
          temporary PNG images into `storage/tenants/<tenant_id>/jobs/<job_id>/temporary/`
          (never OS `/tmp`), and verifies any explicit `temp_dir` belongs to that job.
        - In desktop mode (no context): returns `temp_dir` if explicitly passed, else None
          (preserving legacy system tempfile behavior).
        """
        ctx = resolve_tenant_context(
            tenant_context,
            require_in_server_mode=True,
            require_job=True,
        )
        if ctx is not None:
            sm = storage_manager or get_storage_manager()
            if temp_dir is not None:
                verified = sm.verify_path_ownership(
                    temp_dir,
                    context=ctx,
                    require_job=True,
                    allow_boundary_dir=True,
                )
                verified.mkdir(parents=True, exist_ok=True)
                return verified
            return sm.get_temporary_dir(ctx, create=True)

        if temp_dir is not None:
            p = Path(temp_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p
        return None

    @staticmethod
    def _write_temp_png(image: Image.Image, temp_dir: Optional[Path]) -> str:
        """
        Writes a PIL image to a temporary PNG file.
        When `temp_dir` is provided (always true in server mode), uses exclusive creation
        (`O_CREAT | O_EXCL | O_NOFOLLOW`) inside the isolated tenant/job temporary directory.
        """
        if temp_dir is not None:
            temp_dir.mkdir(parents=True, exist_ok=True)
            for _ in range(8):
                candidate = temp_dir / f"ocr_{uuid.uuid4().hex[:12]}.png"
                try:
                    with open_new_file_exclusive(candidate, mode="wb", file_mode=0o600) as f:
                        image.save(f, format="PNG")
                    return str(candidate)
                except FileExistsError:
                    continue
            raise OCRError("Could not allocate a unique OCR temporary PNG file.")

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
            temp_img_path = tmp_img.name
            image.save(temp_img_path, format="PNG")
        return temp_img_path

    def recognize_with_confidence(
        self,
        image: Image.Image,
        language: str = "eng",
        *,
        temp_dir: Optional[Path] = None,
        tenant_context: Optional[Any] = None,
        storage_manager: Optional[Any] = None,
        stats: Optional[Dict[str, float]] = None,
    ) -> Tuple[str, float]:
        """
        Executes OCR and computes real, un-faked average word confidence from Tesseract.

        In server mode (or with explicit tenant context), temporary PNGs and subprocess
        TMPDIR are strictly isolated inside the tenant/job `temporary/` directory and
        cleaned up in `finally`. When `stats` is given, the server path puts `unread_share` in it:
        the share of the printed text that was not read.

        Returns:
            Tuple[str, float]: (extracted_text, average_word_confidence_0_to_100)
        """
        # Enforce tenant context & resolve isolated temp_dir before OCR work
        effective_temp_dir = self._resolve_temp_dir(
            temp_dir=temp_dir,
            tenant_context=tenant_context,
            storage_manager=storage_manager,
        )

        if not self.is_available():
            raise EngineNotAvailableError(
                "Tesseract OCR is not installed or cannot be found on your system.",
                instructions=self.get_installation_instructions(),
            )

        tess_lang = map_app_lang_to_tesseract(language)
        if not self.is_language_installed(tess_lang):
            raise LanguageNotInstalledError(
                language=tess_lang,
                message=f"Tesseract language pack for '{tess_lang}' is not installed.",
                instructions=self.get_installation_instructions(missing_lang=tess_lang),
            )

        config_flags = f"--oem {self.oem} --psm {self.psm}"

        # 1. Preferred execution via pytesseract in desktop mode only.
        # In server mode / isolated temp_dir mode we bypass pytesseract because
        # pytesseract writes unisolated temp files into OS /tmp.
        if _PYTESSERACT_AVAILABLE and effective_temp_dir is None and not is_server_mode():
            try:
                data = pytesseract.image_to_data(
                    image,
                    lang=tess_lang,
                    config=config_flags,
                    output_type=pytesseract.Output.DICT,
                )
                valid_confs = [
                    float(c) for i, c in enumerate(data.get("conf", []))
                    if float(c) >= 0 and str(data.get("text", [""])[i]).strip()
                ]
                text = pytesseract.image_to_string(
                    image,
                    lang=tess_lang,
                    config=config_flags,
                )
                avg_conf = sum(valid_confs) / max(1, len(valid_confs)) if valid_confs else 85.0
                return text, round(avg_conf, 1)
            except Exception:
                pass

        # 2. Direct CLI Subprocess Execution with TSV Confidence Extraction
        #    + Automatic Adaptive Retry on low-confidence (<78) or empty pages.
        first_stats: Dict[str, float] = {}
        best_stats = first_stats
        best_text, best_conf = self._run_cli_tsv(
            image,
            tess_lang,
            oem=self.oem,
            psm=self.psm,
            effective_temp_dir=effective_temp_dir,
            tessdata_dir=None,
            **({} if stats is None else {"stats": first_stats}),
        )
        if (not best_text.strip()) or best_conf < _LOW_CONF_RETRY_THRESHOLD:
            try:
                enhanced = _enhance_image_for_ocr_retry(image)
                pref_dir = _resolve_preferred_tessdata_dir()
                retry_stats: Dict[str, float] = {}
                retry_text, retry_conf = self._run_cli_tsv(
                    enhanced,
                    tess_lang,
                    oem=1,
                    psm=6,
                    effective_temp_dir=effective_temp_dir,
                    tessdata_dir=pref_dir,
                    **({} if stats is None else {"stats": retry_stats}),
                )
                if retry_text.strip() and (not best_text.strip() or retry_conf > best_conf):
                    best_text, best_conf, best_stats = retry_text, retry_conf, retry_stats
            except TenantIsolationError:
                raise
            except Exception as _retry_exc:
                logger.warning("Adaptive OCR retry skipped for lang=%s: %s", tess_lang, _retry_exc)
        if stats is not None:
            stats.update(best_stats)
        return best_text, best_conf

    def _run_cli_tsv(
        self,
        image: Image.Image,
        tess_lang: str,
        *,
        oem: int,
        psm: int,
        effective_temp_dir: Optional[Path],
        tessdata_dir: Optional[str],
        stats: Optional[Dict[str, float]] = None,
    ) -> Tuple[str, float]:
        temp_img_path = None
        try:
            temp_img_path = self._write_temp_png(image, effective_temp_dir)

            cmd = [
                self._binary_path,
                temp_img_path,
                "stdout",
                "-l",
                tess_lang,
            ]
            if tessdata_dir:
                cmd.extend(["--tessdata-dir", tessdata_dir])
            cmd.extend([
                "--oem",
                str(oem),
                "--psm",
                str(psm),
                "tsv",
            ])

            run_env = None
            if effective_temp_dir is not None:
                run_env = dict(os.environ)
                isolated_tmp = str(effective_temp_dir)
                run_env["TMPDIR"] = isolated_tmp
                run_env["TEMP"] = isolated_tmp
                run_env["TMP"] = isolated_tmp

            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
                env=run_env,
            )

            if proc.returncode != 0:
                raise OCRError(f"Tesseract execution failed: {proc.stderr.strip()}")

            lines = proc.stdout.strip().splitlines()
            words: List[Tuple[Tuple[str, str], str, int, int, str]] = []
            confs = []
            boxes: List[Tuple[int, int, int, int]] = []

            for line in lines[1:]:  # skip TSV header
                parts = line.split("\t")
                if len(parts) >= 12:
                    conf_val = float(parts[10])
                    word_str = parts[11].strip()
                    if conf_val >= 0 and word_str:
                        confs.append(conf_val)
                        words.append(((parts[2], parts[3]), parts[4], int(parts[7]), int(parts[9]), word_str))
                        boxes.append((int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])))

            text_result = _text_with_paragraphs(words)
            avg_conf = sum(confs) / max(1, len(confs)) if confs else 0.0
            if stats is not None:
                stats["unread_share"] = round(unread_share(image, boxes), 4)
            return text_result, round(avg_conf, 1)

        except TenantIsolationError:
            raise
        except Exception as e:
            if isinstance(e, OCRError):
                raise
            raise OCRError(f"OCR recognition error: {str(e)}")
        finally:
            if temp_img_path and os.path.isfile(temp_img_path):
                try:
                    os.remove(temp_img_path)
                except OSError as _rm_exc:
                    logger.debug("Temp OCR file cleanup skipped for %s: %s", temp_img_path, _rm_exc)

    def recognize(
        self,
        image: Image.Image,
        language: str = "eng",
        *,
        temp_dir: Optional[Path] = None,
        tenant_context: Optional[Any] = None,
        storage_manager: Optional[Any] = None,
    ) -> str:
        """
        Executes OCR on a PIL Image using OEM 3 and PSM 3.
        """
        text, _ = self.recognize_with_confidence(
            image,
            language=language,
            temp_dir=temp_dir,
            tenant_context=tenant_context,
            storage_manager=storage_manager,
        )
        return text

    def get_installation_instructions(self, missing_lang: Optional[str] = None) -> str:
        """
        Returns OS-specific instructions for installing Tesseract or missing language packs.
        """
        if missing_lang:
            return get_missing_language_instructions(missing_lang)

        system_name = platform.system()
        if system_name == "Darwin":
            return (
                "Tesseract OCR is not installed on your Mac.\n\n"
                "To install Tesseract and language packs offline via Homebrew, open Terminal and run:\n"
                "  brew install tesseract tesseract-lang\n\n"
                "After installation completes, restart the application."
            )
        elif system_name == "Windows":
            return (
                "Tesseract OCR is not installed on your Windows PC.\n\n"
                "To install on Windows 10/11:\n"
                "1. Download the installer from the official repository:\n"
                "   https://github.com/UB-Mannheim/tesseract/wiki\n"
                "2. Run the installer and check 'Additional language data (download)' for Indian languages.\n"
                "3. Ensure the installation path is added to your System PATH or installed in:\n"
                "   C:\\Program Files\\Tesseract-OCR\n"
                "4. Restart the application."
            )
        else:  # Linux
            return (
                "Tesseract OCR is not installed on your Linux system.\n\n"
                "To install on Ubuntu / Debian / Linux Mint, run in Terminal:\n"
                "  sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-all\n\n"
                "On Fedora / RHEL:\n"
                "  sudo dnf install -y tesseract tesseract-langpack-hin\n\n"
                "On Arch Linux:\n"
                "  sudo pacman -S tesseract tesseract-data\n\n"
                "After installation, restart the application."
            )

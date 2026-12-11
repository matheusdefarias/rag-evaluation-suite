"""Read source files and labeled questions shared by all benchmark modes."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from html.parser import HTMLParser
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from rag_eval.config import DataSettings

LOGGER = logging.getLogger(__name__)
SUFFIXES = {".txt", ".md", ".csv", ".tsv", ".html", ".htm", ".pdf"}


@dataclass(frozen=True)
class Chunk:
    """Represent a passage and the relative path of its source document."""

    source: str
    number: int
    text: str

    @property
    def id(self) -> str:
        """Return a reproducible human-readable ID for this chunk within a corpus."""
        return f"{self.source}#chunk={self.number}"


@dataclass(frozen=True)
class Case:
    """Represent a question, its optional reference answer and its labeled source documents."""

    id: str
    question: str
    expected_answer: str = ""
    sources: tuple[str, ...] = ()
    kind: str = ""


class VisibleHTML(HTMLParser):
    """Collect visible text and discard script, style, and template contents."""

    ignored = {"script", "style", "template"}

    def __init__(self) -> None:
        """Start one independent parser per HTML document."""
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Track HTML regions whose text should never become retrieval content."""
        self.hidden += tag in self.ignored

    def handle_endtag(self, tag: str) -> None:
        """Resume capture after leaving the last nested hidden element."""
        if tag in self.ignored:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data: str) -> None:
        """Keep text nodes found outside the ignored regions."""
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


class CorpusReader:
    """Read supported files and share one lazily initialized OCR model per run."""

    def __init__(self, settings: DataSettings) -> None:
        """Retain the extraction settings without loading optional PDF or OCR libraries."""
        self.settings = settings
        self.ocr = None

    def load(self) -> list[Chunk]:
        """Load a directory in stable order and generate contiguous, overlapping word windows.

        Empty files are reported and skipped. The run fails if there is no usable text.
        Each batch of chunks remains attributable to the original relative path,
        including when two documents in different directories have the same filename.
        """
        directory = self.settings.corpus.resolve()
        if not directory.is_dir():
            raise ValueError(f"Corpus directory does not exist: {directory}")
        chunks = []
        step = self.settings.chunk_words - self.settings.overlap_words
        cache = self.settings.cache_dir.resolve() if self.settings.cache_dir else None
        if cache == directory:
            raise ValueError("data.cache_dir must differ from data.corpus.")
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                continue
            if self.settings.queries and path.resolve() == self.settings.queries.resolve():
                continue
            if cache and cache.is_relative_to(directory) and path.resolve().is_relative_to(cache):
                continue
            words = self.read(path).split()
            if not words:
                LOGGER.warning("No extractable text in %s", path.relative_to(directory))
                continue
            source = path.relative_to(directory).as_posix()
            for number, start in enumerate(range(0, len(words), step), start=1):
                end = start + self.settings.chunk_words
                chunks.append(Chunk(source, number, " ".join(words[start:end])))
                # The final window already contains the tail. Do not emit an overlap-only chunk.
                if end >= len(words):
                    break
        if not chunks:
            raise ValueError(
                f"No usable PDF, CSV, HTML, Markdown, or text documents in {directory}"
            )
        return chunks

    def read(self, path: Path) -> str:
        """Read a single file, reusing cached PDF extraction when bytes and options match."""
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            if self.settings.cache_dir is None:
                return self.read_pdf(path)
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256")
            # Include a cache schema version and every option that changes extraction.
            digest.update(
                repr(
                    (1, self.settings.ocr_languages, self.settings.ocr_dpi, self.settings.ocr_gpu)
                ).encode()
            )
            cache_file = self.settings.cache_dir / f"{digest.hexdigest()}.txt"
            if cache_file.exists():
                return cache_file.read_text(encoding="utf-8")
            text = self.read_pdf(path)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=cache_file.parent, delete=False
            ) as temporary:
                temporary.write(text)
            Path(temporary.name).replace(cache_file)
            return text

        content = read_text(path)
        if suffix in {".html", ".htm"}:
            parser = VisibleHTML()
            parser.feed(content)
            parser.close()
            return " ".join(parser.parts)
        if suffix in {".csv", ".tsv"}:
            return csv_as_text(content, self.settings.csv_max_rows, suffix == ".tsv")
        return content

    def read_pdf(self, path: Path) -> str:
        """Extract pages in order, using EasyOCR only for pages without text."""
        try:
            import pdfplumber
        except ImportError as error:
            raise RuntimeError(
                "PDF input requires the 'pdf' or 'ocr' installation extra."
            ) from error

        pages = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if not text.strip() and self.settings.ocr_languages:
                    import numpy as np

                    if self.ocr is None:
                        try:
                            from easyocr import Reader
                        except ImportError as error:
                            raise RuntimeError(
                                "OCR requires the 'ocr' installation extra."
                            ) from error
                        self.ocr = Reader(self.settings.ocr_languages, gpu=self.settings.ocr_gpu)
                    image = page.to_image(resolution=self.settings.ocr_dpi).original.convert("RGB")
                    text = "\n".join(self.ocr.readtext(np.asarray(image), detail=0, paragraph=True))
                if text.strip():
                    pages.append(text)
        return "\n\n".join(pages)


def read_text(path: Path) -> str:
    """Decode UTF-8 with or without a BOM and support Windows-encoded legacy files."""
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unable to decode {path} as UTF-8 or Windows-1252.")


def csv_as_text(content: str, max_rows: int, tsv: bool = False) -> str:
    """Convert each data row into field-name/value pairs while preserving quoted cells."""
    if not content.strip():
        return ""
    delimiter = "\t" if tsv else ","
    if not tsv:
        try:
            delimiter = csv.Sniffer().sniff(content[:8192], delimiters=",;\t|").delimiter
        except csv.Error:
            pass
    import io

    rows = csv.DictReader(io.StringIO(content), delimiter=delimiter)
    selected = islice(rows, max_rows) if max_rows else rows
    lines = [
        " | ".join(
            f"{key}: {value.strip()}"
            for key, value in row.items()
            if key and value and value.strip()
        )
        for row in selected
    ]
    return "\n".join(filter(None, lines))


def load_cases(path: Path, chunks: list[Chunk]) -> list[Case]:
    """Read current and legacy JSON labels and resolve them to canonical source paths.

    Accept `relevant_documents`, `expected_doc`, or `relevant_doc` as a string or list.
    Match full relative paths first, then an unambiguous basename for legacy datasets.
    Unresolved or ambiguous labels fail fast because scoring them as misses is misleading.
    """
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} must contain a nonempty JSON array of test cases.")
    source_paths = sorted({chunk.source for chunk in chunks})
    by_path: dict[str, list[str]] = defaultdict(list)
    by_name: dict[str, list[str]] = defaultdict(list)
    for source in source_paths:
        by_path[source.casefold()].append(source)
        by_name[source.rsplit("/", 1)[-1].casefold()].append(source)

    cases = []
    seen: set[str] = set()
    for number, row in enumerate(raw, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Case #{number} must be a JSON object.")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Case #{number} must have a nonempty question.")
        case_id = str(row.get("id", f"q{number:04d}")).strip()
        if not case_id or case_id in seen:
            raise ValueError(f"Blank or duplicate case ID: {case_id!r}.")
        seen.add(case_id)
        legacy = "relevant_documents" not in row
        labels = row.get("relevant_documents", row.get("expected_doc", row.get("relevant_doc", [])))
        labels = [labels] if isinstance(labels, str) else labels
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
            raise ValueError(f"Case {case_id} source labels must be a string or a list of strings.")
        canonical = []
        for label in labels:
            # Older LLM cases use an empty string as a placeholder for an unlabeled source.
            if legacy and not label.strip():
                continue
            key = re.sub(r"^\./", "", label.strip().replace("\\", "/")).casefold()
            candidates = by_path.get(key, by_name.get(key.rsplit("/", 1)[-1], []))
            if len(candidates) != 1:
                status = "ambiguous" if candidates else "missing"
                raise ValueError(f"Case {case_id} references a {status} document: {label!r}.")
            canonical.append(candidates[0])
        reference = row.get("expected_answer", "")
        if not isinstance(reference, str):
            raise ValueError(f"Case {case_id} expected_answer must be a string.")
        cases.append(
            Case(
                case_id,
                question.strip(),
                reference.strip(),
                tuple(dict.fromkeys(canonical)),
                str(row.get("type", "")),
            )
        )
    return cases

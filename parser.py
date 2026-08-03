"""Извлечение и очистка текста из PDF-резюме."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO

import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfparser import PDFSyntaxError


MAX_RESUME_CHARS = 6000
PDF_SIGNATURE = b"%PDF-"

NAME_LABEL_PATTERN = re.compile(
    r"(?:candidate\s+(?:alias|name)|full\s+name|name|фио|имя)\s*[:\-]\s*"
    r"([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё'’-]+(?:\s+[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё'’-]+){1,3})"
    r"(?=\s+(?:target\s+role|experience|skills|summary|опыт|навыки|должность)\s*[:\-]|[.;]|$)",
    flags=re.IGNORECASE,
)


class ResumeParsingError(ValueError):
    """Понятная пользователю ошибка обработки резюме."""


class InvalidPDFError(ResumeParsingError):
    """Загруженный файл не является корректным PDF."""


class ProtectedPDFError(ResumeParsingError):
    """PDF защищён паролем и не может быть прочитан."""


class NoExtractableTextError(ResumeParsingError):
    """В PDF отсутствует доступный текстовый слой."""


def clean_resume_text(text: str, max_chars: int = MAX_RESUME_CHARS) -> str:
    """Очистить извлечённый текст и ограничить его безопасной длиной."""

    if max_chars <= 0:
        raise ValueError("max_chars должен быть положительным числом.")

    # Удаляем NUL и управляющие символы, сохраняя обычные пробелы и переносы.
    text = text.replace("\x00", " ")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = text.replace("\t", " ")

    # Склеиваем переносы внутри слов и затем превращаем документ в одну строку.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text[:max_chars].rstrip()


def extract_candidate_name(resume_text: str) -> str | None:
    """Найти явно подписанное имя в резюме без передачи текста в API."""

    match = NAME_LABEL_PATTERN.search(resume_text[:1500])
    if not match:
        return None

    candidate_name = re.sub(r"\s+", " ", match.group(1)).strip()
    return candidate_name[:100] or None


def _read_uploaded_file(file: BinaryIO) -> bytes:
    """Прочитать бинарный файл независимо от текущего положения указателя."""

    try:
        file.seek(0)
    except (AttributeError, OSError):
        pass

    content = file.read()
    if not isinstance(content, bytes):
        raise InvalidPDFError("Не удалось прочитать загруженный файл как PDF.")
    return content


def extract_text_from_pdf(
    file: BinaryIO,
    filename: str | None = None,
    max_chars: int = MAX_RESUME_CHARS,
) -> str:
    """Извлечь и очистить текст со всех страниц загруженного PDF."""

    resolved_name = filename or getattr(file, "name", "")
    if resolved_name and Path(resolved_name).suffix.lower() != ".pdf":
        raise InvalidPDFError("Загрузите файл в формате PDF.")

    content = _read_uploaded_file(file)
    if not content:
        raise InvalidPDFError("Загруженный PDF-файл пуст.")
    if not content.lstrip().startswith(PDF_SIGNATURE):
        raise InvalidPDFError("Файл не является PDF или имеет неверный формат.")

    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            if getattr(pdf.doc, "is_extractable", True) is False:
                raise ProtectedPDFError(
                    "PDF защищён: извлечение текста запрещено настройками файла."
                )

            page_texts = [page.extract_text() or "" for page in pdf.pages]
    except ProtectedPDFError:
        raise
    except PDFPasswordIncorrect as exc:
        raise ProtectedPDFError(
            "PDF защищён паролем. Загрузите незашифрованную копию резюме."
        ) from exc
    except (PDFSyntaxError, EOFError, OSError, ValueError) as exc:
        raise InvalidPDFError(
            "PDF повреждён или имеет неподдерживаемую структуру."
        ) from exc
    except Exception as exc:
        # Не раскрываем внутренние данные библиотеки в интерфейсе Streamlit.
        raise InvalidPDFError("Не удалось обработать PDF-файл.") from exc

    cleaned_text = clean_resume_text("\n".join(page_texts), max_chars=max_chars)
    if not cleaned_text:
        raise NoExtractableTextError(
            "В PDF нет извлекаемого текста. Возможно, это скан без текстового слоя; "
            "загрузите PDF с доступным текстом."
        )

    return cleaned_text

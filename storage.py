"""Безопасное сохранение и чтение истории анализов."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from models import CandidateAnalysis
from scoring import ScoreBreakdown


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_HISTORY_PATH = PROJECT_DIR / "data" / "candidates_history.json"
HISTORY_FIELDS = (
    "id",
    "created_at",
    "candidate_name",
    "vacancy_title",
    "score",
    "hard_skills_score",
    "experience_score",
    "soft_skills_score",
    "weights",
    "strengths",
    "weaknesses",
    "missing_skills",
    "summary",
)


class StorageError(RuntimeError):
    """Понятная пользователю ошибка работы с историей."""


def ensure_history_file(path: Path = DEFAULT_HISTORY_PATH) -> Path:
    """Создать папку и пустой JSON-массив, если истории ещё нет."""

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("[]\n", encoding="utf-8")
    except OSError as exc:
        raise StorageError("Не удалось создать файл истории анализов.") from exc
    return path


def load_history(path: Path = DEFAULT_HISTORY_PATH) -> list[dict[str, Any]]:
    """Прочитать историю и отсортировать кандидатов по убыванию score."""

    history_path = ensure_history_file(path)
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StorageError("Файл истории повреждён или недоступен для чтения.") from exc

    if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
        raise StorageError("Файл истории должен содержать JSON-массив записей.")

    return sorted(data, key=lambda item: item.get("score", 0), reverse=True)


def _write_history_atomic(records: list[dict[str, Any]], path: Path) -> None:
    """Записать JSON через временный файл, не оставляя частичную историю."""

    ensure_history_file(path)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix="history_",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            json.dump(records, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary_name = temporary.name
        os.replace(temporary_name, path)
    except OSError as exc:
        if temporary_name:
            try:
                Path(temporary_name).unlink(missing_ok=True)
            except OSError:
                pass
        raise StorageError("Не удалось сохранить историю анализов.") from exc


def vacancy_title_from_text(vacancy_text: str, max_length: int = 100) -> str:
    """Получить безопасное краткое название из первой непустой строки вакансии."""

    first_line = next(
        (line.strip() for line in vacancy_text.splitlines() if line.strip()),
        "Вакансия без названия",
    )
    return first_line[:max_length]


def save_analysis(
    candidate_name: str,
    vacancy_text: str,
    analysis: CandidateAnalysis,
    scoring: ScoreBreakdown,
    path: Path = DEFAULT_HISTORY_PATH,
) -> dict[str, Any]:
    """Добавить одну минимальную запись без PDF и полного текста резюме."""

    record: dict[str, Any] = {
        "id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidate_name": candidate_name.strip(),
        "vacancy_title": vacancy_title_from_text(vacancy_text),
        "score": scoring.final_score,
        "hard_skills_score": analysis.hard_skills_score,
        "experience_score": analysis.experience_score,
        "soft_skills_score": analysis.soft_skills_score,
        "weights": "/".join(str(value) for value in (
            round(scoring.hard_skills_weight * 100),
            round(scoring.experience_weight * 100),
            round(scoring.soft_skills_weight * 100),
        )),
        "strengths": analysis.strengths,
        "weaknesses": analysis.weaknesses,
        "missing_skills": analysis.missing_skills,
        "summary": analysis.summary,
    }
    records = load_history(path)
    records.append(record)
    records.sort(key=lambda item: item.get("score", 0), reverse=True)
    _write_history_atomic(records, path)
    return record


def delete_history_records(
    record_ids: list[str] | set[str],
    path: Path = DEFAULT_HISTORY_PATH,
) -> int:
    """Удалить только явно выбранные записи и вернуть их количество."""

    selected_ids = {str(record_id) for record_id in record_ids if record_id}
    if not selected_ids:
        return 0

    records = load_history(path)
    remaining = [record for record in records if str(record.get("id")) not in selected_ids]
    deleted_count = len(records) - len(remaining)
    if deleted_count:
        _write_history_atomic(remaining, path)
    return deleted_count


def history_as_json(records: list[dict[str, Any]]) -> str:
    return json.dumps(records, ensure_ascii=False, indent=2)


def history_as_csv(records: list[dict[str, Any]]) -> str:
    """Преобразовать историю в CSV; списки объединить через точку с запятой."""

    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        row = dict(record)
        for field in ("strengths", "weaknesses", "missing_skills"):
            value = row.get(field, [])
            row[field] = "; ".join(value) if isinstance(value, list) else str(value)
        writer.writerow(row)
    return output.getvalue()

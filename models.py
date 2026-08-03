"""Структуры данных и безопасная проверка ответа языковой модели."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping


SCORE_FIELDS = (
    "score",
    "hard_skills_score",
    "experience_score",
    "soft_skills_score",
)
LIST_FIELDS = ("strengths", "weaknesses", "missing_skills")
REQUIRED_FIELDS = (*SCORE_FIELDS, *LIST_FIELDS, "summary")


class AnalysisValidationError(ValueError):
    """Ответ модели нельзя безопасно использовать в приложении."""


@dataclass(frozen=True)
class CandidateAnalysis:
    """Проверенный результат анализа кандидата."""

    score: int
    hard_skills_score: int
    experience_score: int
    soft_skills_score: int
    strengths: list[str]
    weaknesses: list[str]
    missing_skills: list[str]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def strip_markdown_fences(raw_text: str) -> str:
    """Удалить типичные Markdown-ограждения без выполнения содержимого."""

    text = raw_text.strip().lstrip("\ufeff")
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_object(raw_text: str) -> str:
    """Выделить первый сбалансированный JSON-объект с учётом строк."""

    text = strip_markdown_fences(raw_text)
    start = text.find("{")
    if start < 0:
        raise AnalysisValidationError("Ответ модели не содержит JSON-объект.")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    raise AnalysisValidationError("JSON-объект в ответе модели не завершён.")


def _validate_score(field: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisValidationError(f"Поле {field} должно быть числом.")
    if isinstance(value, float) and not value.is_integer():
        raise AnalysisValidationError(f"Поле {field} должно быть целым числом.")

    score = int(value)
    if not 0 <= score <= 100:
        raise AnalysisValidationError(f"Поле {field} должно быть от 0 до 100.")
    return score


def _validate_string_list(field: str, value: Any) -> list[str]:
    if not isinstance(value, list):
        raise AnalysisValidationError(f"Поле {field} должно быть массивом строк.")
    if any(not isinstance(item, str) for item in value):
        raise AnalysisValidationError(f"Поле {field} должно содержать только строки.")
    return [item.strip() for item in value if item.strip()]


def validate_analysis_data(data: Mapping[str, Any]) -> CandidateAnalysis:
    """Проверить обязательные поля, типы и диапазоны результата."""

    if not isinstance(data, Mapping):
        raise AnalysisValidationError("Корень ответа должен быть JSON-объектом.")

    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        raise AnalysisValidationError(
            "В ответе модели отсутствуют поля: " + ", ".join(missing)
        )

    summary = data["summary"]
    if not isinstance(summary, str):
        raise AnalysisValidationError("Поле summary должно быть строкой.")

    return CandidateAnalysis(
        score=_validate_score("score", data["score"]),
        hard_skills_score=_validate_score(
            "hard_skills_score", data["hard_skills_score"]
        ),
        experience_score=_validate_score("experience_score", data["experience_score"]),
        soft_skills_score=_validate_score("soft_skills_score", data["soft_skills_score"]),
        strengths=_validate_string_list("strengths", data["strengths"]),
        weaknesses=_validate_string_list("weaknesses", data["weaknesses"]),
        missing_skills=_validate_string_list("missing_skills", data["missing_skills"]),
        summary=summary.strip(),
    )


def parse_analysis_response(raw_text: str) -> CandidateAnalysis:
    """Безопасно преобразовать ответ модели в проверенную структуру."""

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise AnalysisValidationError("Модель вернула пустой ответ.")

    json_text = extract_json_object(raw_text)
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise AnalysisValidationError("Ответ модели содержит повреждённый JSON.") from exc

    return validate_analysis_data(parsed)


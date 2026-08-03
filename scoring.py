"""Программный расчёт итоговой оценки кандидата."""

from __future__ import annotations

import math
from dataclasses import dataclass

from models import CandidateAnalysis


HARD_SKILLS_WEIGHT = 0.50
EXPERIENCE_WEIGHT = 0.35
SOFT_SKILLS_WEIGHT = 0.15
WEIGHT_TOLERANCE = 1e-9


class ScoringError(ValueError):
    """Некорректные оценки или веса расчёта."""


@dataclass(frozen=True)
class ScoringWeights:
    """Настраиваемые веса; сумма всегда должна быть равна 100%."""

    hard_skills: float = HARD_SKILLS_WEIGHT
    experience: float = EXPERIENCE_WEIGHT
    soft_skills: float = SOFT_SKILLS_WEIGHT

    def __post_init__(self) -> None:
        values = (self.hard_skills, self.experience, self.soft_skills)
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
            raise ScoringError("Каждый вес должен находиться в диапазоне от 0% до 100%.")
        if not math.isclose(sum(values), 1.0, abs_tol=WEIGHT_TOLERANCE):
            raise ScoringError("Сумма весов оценки должна быть равна 100%.")

    @classmethod
    def from_percentages(
        cls,
        hard_skills: int | float,
        experience: int | float,
        soft_skills: int | float,
    ) -> "ScoringWeights":
        return cls(
            hard_skills=float(hard_skills) / 100,
            experience=float(experience) / 100,
            soft_skills=float(soft_skills) / 100,
        )

    def as_percentages(self) -> tuple[int, int, int]:
        return (
            round(self.hard_skills * 100),
            round(self.experience * 100),
            round(self.soft_skills * 100),
        )


@dataclass(frozen=True)
class ScoreBreakdown:
    """Прозрачный результат программного расчёта."""

    final_score: int
    hard_skills_score: int
    experience_score: int
    soft_skills_score: int
    hard_skills_weight: float = HARD_SKILLS_WEIGHT
    experience_weight: float = EXPERIENCE_WEIGHT
    soft_skills_weight: float = SOFT_SKILLS_WEIGHT


def _validate_component(name: str, value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScoringError(f"Оценка {name} должна быть числом.")
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ScoringError(f"Оценка {name} должна находиться в диапазоне от 0 до 100.")
    return float(value)


def _round_half_up(value: float) -> int:
    """Округлить положительное число: значение .5 всегда округляется вверх."""

    return math.floor(value + 0.5)


def calculate_weighted_score(
    hard_skills_score: int | float,
    experience_score: int | float,
    soft_skills_score: int | float,
    weights: ScoringWeights | None = None,
) -> int:
    """Рассчитать итоговый балл по выбранным весам."""

    active_weights = weights or ScoringWeights()

    hard = _validate_component("hard skills", hard_skills_score)
    experience = _validate_component("experience", experience_score)
    soft = _validate_component("soft skills", soft_skills_score)

    weighted = (
        hard * active_weights.hard_skills
        + experience * active_weights.experience
        + soft * active_weights.soft_skills
    )
    return max(0, min(100, _round_half_up(weighted)))


def score_analysis(
    analysis: CandidateAnalysis,
    weights: ScoringWeights | None = None,
) -> ScoreBreakdown:
    """Рассчитать итог, не доверяя предварительному полю score модели."""

    active_weights = weights or ScoringWeights()
    final_score = calculate_weighted_score(
        hard_skills_score=analysis.hard_skills_score,
        experience_score=analysis.experience_score,
        soft_skills_score=analysis.soft_skills_score,
        weights=active_weights,
    )
    return ScoreBreakdown(
        final_score=final_score,
        hard_skills_score=analysis.hard_skills_score,
        experience_score=analysis.experience_score,
        soft_skills_score=analysis.soft_skills_score,
        hard_skills_weight=active_weights.hard_skills,
        experience_weight=active_weights.experience,
        soft_skills_weight=active_weights.soft_skills,
    )

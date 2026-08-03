"""Streamlit-интерфейс приложения прескоринга кандидатов."""

from __future__ import annotations

import streamlit as st

from ai_service import (
    AIServiceError,
    get_configured_model_name,
    get_provider_for_model,
    request_candidate_analysis,
)
from models import CandidateAnalysis
from parser import ResumeParsingError, extract_candidate_name, extract_text_from_pdf
from scoring import ScoreBreakdown, ScoringError, ScoringWeights, score_analysis
from storage import (
    StorageError,
    delete_history_records,
    history_as_csv,
    history_as_json,
    load_history,
    save_analysis,
)


st.set_page_config(
    page_title="ИИ-прескоринг кандидатов",
    page_icon="📋",
    layout="wide",
)

COMPARISON_MODEL = "gpt-4o-mini"


def render_string_list(items: list[str], empty_message: str) -> None:
    """Показать краткий список или нейтральное сообщение."""

    if not items:
        st.write(empty_message)
        return
    for item in items:
        st.markdown(f"- {item}")


def render_analysis(
    candidate_name: str,
    analysis: CandidateAnalysis,
    scoring: ScoreBreakdown,
) -> None:
    """Показать проверенный результат и программный итоговый балл."""

    st.divider()
    st.subheader(f"Результат: {candidate_name}")

    score_column, progress_column = st.columns([1, 3], vertical_alignment="center")
    with score_column:
        st.metric("Итоговый балл", f"{scoring.final_score}/100")
    with progress_column:
        st.progress(scoring.final_score)
        st.caption("Рассчитано программно по весам 50% / 35% / 15%")

    hard_column, experience_column, soft_column = st.columns(3)
    hard_column.metric("Hard skills", f"{scoring.hard_skills_score}/100")
    experience_column.metric("Релевантный опыт", f"{scoring.experience_score}/100")
    soft_column.metric("Soft skills", f"{scoring.soft_skills_score}/100")

    strengths_column, weaknesses_column, missing_column = st.columns(3)
    with strengths_column:
        st.markdown("#### Сильные стороны")
        render_string_list(analysis.strengths, "Не выявлены.")
    with weaknesses_column:
        st.markdown("#### Слабые стороны")
        render_string_list(analysis.weaknesses, "Не выявлены.")
    with missing_column:
        st.markdown("#### Недостающие навыки")
        render_string_list(analysis.missing_skills, "Не выявлены.")

    st.markdown("#### Итоговое резюме соответствия")
    st.write(analysis.summary or "Модель не предоставила итоговое резюме.")


def render_model_comparison(comparison: list[dict[str, object]]) -> None:
    """Показать результаты двух моделей на одних входных данных."""

    st.divider()
    st.subheader("Сравнение моделей")
    table_rows = [
        {
            "Модель": item["model"],
            "Итог": item["scoring"].final_score,
            "Hard skills": item["analysis"].hard_skills_score,
            "Опыт": item["analysis"].experience_score,
            "Soft skills": item["analysis"].soft_skills_score,
        }
        for item in comparison
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)

    for item in comparison:
        analysis = item["analysis"]
        with st.expander(f"Вывод модели {item['model']}"):
            st.write(analysis.summary or "Итоговое резюме отсутствует.")
            st.markdown("**Сильные стороны:**")
            render_string_list(analysis.strengths, "Не выявлены.")
            st.markdown("**Недостающие навыки:**")
            render_string_list(analysis.missing_skills, "Не выявлены.")


def validate_inputs(
    vacancy_text: str,
    candidate_name: str,
    uploaded_resume: object | None,
) -> list[str]:
    """Вернуть понятный перечень незаполненных обязательных данных."""

    missing: list[str] = []
    if not vacancy_text.strip():
        missing.append("описание вакансии")
    if not candidate_name.strip():
        missing.append("имя тестового кандидата")
    if uploaded_resume is None:
        missing.append("PDF-резюме")
    return missing


def render_weight_controls() -> tuple[ScoringWeights | None, int]:
    """Показать динамические веса и вернуть конфигурацию при сумме 100%."""

    with st.sidebar:
        st.header("Настройка оценки")
        st.caption("Измените вклад каждого критерия в итоговый балл.")
        hard_weight = st.slider("Hard skills, %", 0, 100, 50, 5)
        experience_weight = st.slider("Релевантный опыт, %", 0, 100, 35, 5)
        soft_weight = st.slider("Soft skills, %", 0, 100, 15, 5)
        total = hard_weight + experience_weight + soft_weight
        if total == 100:
            st.success("Сумма весов: 100%")
            return (
                ScoringWeights.from_percentages(
                    hard_weight,
                    experience_weight,
                    soft_weight,
                ),
                total,
            )
        st.error(f"Сумма весов: {total}%. Установите ровно 100%.")
        return None, total


def main() -> None:
    scoring_weights, weights_total = render_weight_controls()
    st.title("ИИ-ассистент для прескоринга кандидатов")
    st.write(
        "Сравнивает тестовое PDF-резюме с вакансией, рассчитывает прозрачный "
        "балл соответствия и показывает ключевые выводы."
    )
    st.warning(
        "Используйте только вымышленные данные. Решение модели является "
        "предварительной оценкой и не заменяет решение HR-специалиста."
    )

    vacancy_text = st.text_area(
        "Описание вакансии",
        height=220,
        placeholder="Вставьте требования, обязанности и желаемый опыт...",
    )
    uploaded_resume = st.file_uploader(
        "PDF-резюме",
        type=["pdf"],
        accept_multiple_files=False,
        help="Поддерживаются PDF с текстовым слоем. OCR для сканов не используется.",
    )

    if uploaded_resume is not None:
        resume_signature = (uploaded_resume.name, uploaded_resume.size)
        if st.session_state.get("resume_signature") != resume_signature:
            try:
                preview_text = extract_text_from_pdf(
                    uploaded_resume,
                    filename=uploaded_resume.name,
                )
                detected_name = extract_candidate_name(preview_text)
                if detected_name:
                    st.session_state["candidate_name_input"] = detected_name
                    st.session_state["name_detection_message"] = (
                        f"Имя найдено в резюме: {detected_name}"
                    )
                else:
                    st.session_state["candidate_name_input"] = ""
                    st.session_state["name_detection_message"] = (
                        "Имя не удалось определить автоматически — введите его вручную."
                    )
                st.session_state["resume_signature"] = resume_signature
            except ResumeParsingError as exc:
                st.session_state["candidate_name_input"] = ""
                st.session_state["name_detection_message"] = str(exc)
                st.session_state["resume_signature"] = resume_signature

    candidate_name = st.text_input(
        "Имя тестового кандидата",
        key="candidate_name_input",
        placeholder="Определится из PDF или введите вручную",
        help="Поле заполняется автоматически, если в резюме явно указано имя.",
    )
    if uploaded_resume is not None and st.session_state.get("name_detection_message"):
        st.caption(st.session_state["name_detection_message"])

    if st.button("Проанализировать кандидата", type="primary", width="stretch"):
        missing = validate_inputs(vacancy_text, candidate_name, uploaded_resume)
        if weights_total != 100 or scoring_weights is None:
            st.error("Сумма весов должна быть равна 100% перед запуском анализа.")
        elif missing:
            st.error("Заполните обязательные данные: " + ", ".join(missing) + ".")
        else:
            try:
                with st.spinner("Извлекаем текст и анализируем соответствие..."):
                    resume_text = extract_text_from_pdf(
                        uploaded_resume,
                        filename=uploaded_resume.name,
                    )
                    analysis = request_candidate_analysis(vacancy_text, resume_text)
                    scoring = score_analysis(analysis, weights=scoring_weights)
                    save_analysis(
                        candidate_name=candidate_name,
                        vacancy_text=vacancy_text,
                        analysis=analysis,
                        scoring=scoring,
                    )
                    st.session_state["latest_analysis"] = {
                        "candidate_name": candidate_name.strip(),
                        "analysis": analysis,
                        "scoring": scoring,
                    }
            except (ResumeParsingError, AIServiceError, ScoringError, StorageError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Не удалось завершить анализ. Проверьте данные и повторите попытку.")

    st.caption(
        f"Дополнительно можно сравнить основную модель с {COMPARISON_MODEL}. "
        "Сравнение выполняет два платных API-запроса и не сохраняется в обычную историю."
    )
    if st.button("Сравнить две модели", width="stretch"):
        missing = validate_inputs(vacancy_text, candidate_name, uploaded_resume)
        if weights_total != 100 or scoring_weights is None:
            st.error("Сумма весов должна быть равна 100% перед сравнением моделей.")
        elif missing:
            st.error("Заполните обязательные данные: " + ", ".join(missing) + ".")
        else:
            try:
                with st.spinner("Анализируем одинаковые данные двумя моделями..."):
                    resume_text = extract_text_from_pdf(
                        uploaded_resume,
                        filename=uploaded_resume.name,
                    )
                    primary_model = get_configured_model_name()
                    comparison_results: list[dict[str, object]] = []
                    for model_name in (primary_model, COMPARISON_MODEL):
                        analysis = request_candidate_analysis(
                            vacancy_text,
                            resume_text,
                            provider=get_provider_for_model(model_name),
                        )
                        comparison_results.append(
                            {
                                "model": model_name,
                                "analysis": analysis,
                                "scoring": score_analysis(
                                    analysis,
                                    weights=scoring_weights,
                                ),
                            }
                        )
                    st.session_state["model_comparison"] = comparison_results
            except (ResumeParsingError, AIServiceError, ScoringError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Не удалось сравнить модели. Повторите попытку позже.")

    latest = st.session_state.get("latest_analysis")
    if latest:
        render_analysis(
            candidate_name=latest["candidate_name"],
            analysis=latest["analysis"],
            scoring=latest["scoring"],
        )

    comparison = st.session_state.get("model_comparison")
    if comparison:
        render_model_comparison(comparison)

    st.divider()
    st.subheader("История проверенных кандидатов")
    deleted_message = st.session_state.pop("history_deleted_message", None)
    if deleted_message:
        st.success(deleted_message)
    try:
        history = load_history()
    except StorageError as exc:
        st.error(str(exc))
        history = []

    if history:
        table_rows = [
            {
                "Кандидат": item.get("candidate_name", ""),
                "Вакансия": item.get("vacancy_title", ""),
                "Итог": item.get("score", 0),
                "Hard skills": item.get("hard_skills_score", 0),
                "Опыт": item.get("experience_score", 0),
                "Soft skills": item.get("soft_skills_score", 0),
                "Веса H/E/S": item.get("weights", "50/35/15"),
                "Дата (UTC)": item.get("created_at", ""),
            }
            for item in history
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)

        json_column, csv_column = st.columns(2)
        json_column.download_button(
            "Скачать историю в JSON",
            data=history_as_json(history),
            file_name="candidates_history.json",
            mime="application/json",
            width="stretch",
        )
        csv_column.download_button(
            "Скачать историю в CSV",
            data=history_as_csv(history).encode("utf-8-sig"),
            file_name="candidates_history.csv",
            mime="text/csv",
            width="stretch",
        )

        st.markdown("#### Управление историей")
        records_by_id = {str(item.get("id")): item for item in history}
        selected_ids = st.multiselect(
            "Выберите ненужные записи",
            options=list(records_by_id),
            format_func=lambda record_id: (
                f"{records_by_id[record_id].get('candidate_name', 'Без имени')} — "
                f"{records_by_id[record_id].get('score', 0)}/100"
            ),
            placeholder="Выберите одного или нескольких кандидатов",
        )
        deletion_confirmed = st.checkbox(
            "Подтверждаю удаление выбранных записей",
            value=False,
        )
        if st.button(
            "Удалить выбранные записи",
            disabled=not selected_ids or not deletion_confirmed,
            width="stretch",
        ):
            try:
                deleted_count = delete_history_records(selected_ids)
                st.session_state["history_deleted_message"] = (
                    f"Удалено записей: {deleted_count}."
                )
                st.rerun()
            except StorageError as exc:
                st.error(str(exc))
    else:
        st.info("История пока пуста. Выполните первый анализ тестового кандидата.")


if __name__ == "__main__":
    main()

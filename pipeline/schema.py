"""Схема результата пайплайна и заранее заданный критерий решения задачи."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


VALID_ACTIONS = ("reply", "ask_clarification", "handoff", "no_data")

EXPECTED_STATUS_TO_ACTION = {
    "ok": "reply",
    "no_match": "no_data",
    "needs_clarification": "ask_clarification",
    "needs_handoff": "handoff",
}

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class PipelineOutput:
    """Структурированный результат, которым пользуется администратор салона."""

    action: str
    client_draft: str
    staff_note: str
    used_chunk_ids: list[str]
    requires_staff: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "client_draft": self.client_draft,
            "staff_note": self.staff_note,
            "used_chunk_ids": list(self.used_chunk_ids),
            "requires_staff": self.requires_staff,
        }


@dataclass(frozen=True)
class ResolutionCheck:
    """Исход проверки задачи по заранее зафиксированному бинарному критерию."""

    solved: bool
    reason: str
    llm_consistent_with_retrieval: bool
    llm_consistency_reason: str


def parse_pipeline_output(raw_text: str, allowed_chunk_ids: set[str]) -> tuple[PipelineOutput | None, str | None]:
    """Разобрать и проверить JSON-ответ модели.

    Возвращает `(PipelineOutput, None)` при успехе или `(None, reason)` при ошибке формата/схемы.
    """
    text = (raw_text or "").strip()
    if not text:
        return None, "empty_response"

    fence = CODE_FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None, "invalid_json"

    if not isinstance(data, dict):
        return None, "json_not_object"

    action = data.get("action")
    if not isinstance(action, str) or action not in VALID_ACTIONS:
        return None, "invalid_action"

    client_draft = data.get("client_draft")
    if not isinstance(client_draft, str) or len(client_draft.strip()) < 15:
        return None, "invalid_client_draft"
    if not CYRILLIC_RE.search(client_draft):
        return None, "non_russian_draft"

    staff_note = data.get("staff_note")
    if not isinstance(staff_note, str):
        return None, "invalid_staff_note"

    used_chunk_ids = data.get("used_chunk_ids")
    if not isinstance(used_chunk_ids, list) or not all(isinstance(item, str) for item in used_chunk_ids):
        return None, "invalid_used_chunk_ids"

    requires_staff = data.get("requires_staff")
    if not isinstance(requires_staff, bool):
        return None, "invalid_requires_staff"

    # Нормализуем дубликаты, сохраняя порядок.
    deduped_ids = list(dict.fromkeys(item.strip() for item in used_chunk_ids if item.strip()))
    if any(chunk_id not in allowed_chunk_ids for chunk_id in deduped_ids):
        return None, "hallucinated_chunk_id"

    if requires_staff and len(staff_note.strip()) < 10:
        return None, "missing_staff_note"

    return (
        PipelineOutput(
            action=action,
            client_draft=client_draft.strip(),
            staff_note=staff_note.strip(),
            used_chunk_ids=deduped_ids,
            requires_staff=requires_staff,
        ),
        None,
    )


def _check_against_status(
    output: PipelineOutput,
    target_status: str,
    required_ids: set[str],
    *,
    require_all_ids: bool,
) -> tuple[bool, str]:
    expected_action = EXPECTED_STATUS_TO_ACTION[target_status]
    if output.action != expected_action:
        return False, f"wrong_action:{output.action}!={expected_action}"

    if target_status == "ok":
        if output.requires_staff:
            return False, "unexpected_requires_staff"
        if not output.used_chunk_ids:
            return False, "missing_used_chunk_ids"
        if require_all_ids and not (required_ids <= set(output.used_chunk_ids)):
            return False, "missing_expected_chunk_id"
        return True, "ok"

    if target_status == "no_match":
        if not output.requires_staff:
            return False, "missing_requires_staff"
        if output.used_chunk_ids:
            return False, "unexpected_chunk_ids"
        return True, "ok"

    if target_status == "needs_clarification":
        if output.used_chunk_ids:
            return False, "unexpected_chunk_ids"
        if "?" not in output.client_draft:
            return False, "missing_clarification_question"
        return True, "ok"

    if target_status == "needs_handoff":
        if not output.requires_staff:
            return False, "missing_requires_staff"
        if output.used_chunk_ids:
            return False, "unexpected_chunk_ids"
        return True, "ok"

    return False, f"unknown_status:{target_status}"


def evaluate_resolution(
    *,
    output: PipelineOutput | None,
    parse_or_api_error: str | None,
    retrieval_status: str,
    retrieved_chunk_ids: list[str],
    expected_status: str,
    expected_ids: list[str],
) -> ResolutionCheck:
    """Оценить исход одного запуска пайплайна.

    Основной бинарный критерий (`solved`) проверяет сквозное решение задачи
    относительно эталонной разметки из второго чекпоинта (`expected_status`,
    `expected_ids`). Диагностический флаг `llm_consistent_with_retrieval`
    показывает, корректно ли сработала LLM на том контексте, который ей
    передал `context_search`.
    """
    if output is None:
        reason = parse_or_api_error or "no_output"
        return ResolutionCheck(
            solved=False,
            reason=reason,
            llm_consistent_with_retrieval=False,
            llm_consistency_reason=reason,
        )

    llm_ok, llm_reason = _check_against_status(
        output,
        retrieval_status,
        set(retrieved_chunk_ids),
        require_all_ids=False,
    )

    retrieval_status_match = retrieval_status == expected_status
    retrieval_ids_ok = (expected_status != "ok") or (set(expected_ids) <= set(retrieved_chunk_ids))

    if not retrieval_status_match:
        return ResolutionCheck(
            solved=False,
            reason=f"retrieval_status_miss:{retrieval_status}!={expected_status}",
            llm_consistent_with_retrieval=llm_ok,
            llm_consistency_reason=llm_reason,
        )
    if not retrieval_ids_ok:
        return ResolutionCheck(
            solved=False,
            reason="retrieval_missing_expected_chunk",
            llm_consistent_with_retrieval=llm_ok,
            llm_consistency_reason=llm_reason,
        )

    e2e_ok, e2e_reason = _check_against_status(
        output,
        expected_status,
        set(expected_ids),
        require_all_ids=True,
    )
    return ResolutionCheck(
        solved=e2e_ok,
        reason="solved" if e2e_ok else e2e_reason,
        llm_consistent_with_retrieval=llm_ok,
        llm_consistency_reason=llm_reason,
    )

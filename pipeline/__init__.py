"""Сквозной LLM-пайплайн SalonFlow: сборка контекста + генерация ответа для сотрудника."""

from .runner import PipelineRun, SalonFlowPipeline
from .schema import VALID_ACTIONS, PipelineOutput, ResolutionCheck, evaluate_resolution

__all__ = [
    "PipelineOutput",
    "PipelineRun",
    "ResolutionCheck",
    "SalonFlowPipeline",
    "VALID_ACTIONS",
    "evaluate_resolution",
]

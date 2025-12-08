"""Student digital twin package exposing major modules."""

from .text2skill.model import Text2SkillModel, graph_regularization, train_text2skill
from .task_recommender.model import SkillTaskRecommender, train_recommender
from .distillation.trainer import (
    StudentTutorModel,
    MultiSignalDistillationDataset,
    compute_multisignal_loss,
    train_distillation,
)

__all__ = [
    "Text2SkillModel",
    "graph_regularization",
    "train_text2skill",
    "SkillTaskRecommender",
    "train_recommender",
    "StudentTutorModel",
    "MultiSignalDistillationDataset",
    "compute_multisignal_loss",
    "train_distillation",
]

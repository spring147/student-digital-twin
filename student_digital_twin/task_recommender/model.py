"""Skill-to-task recommender using graph-guided embeddings."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class SkillTaskRecommender(nn.Module):
    def __init__(
        self,
        num_skills: int,
        num_tasks: int,
        embed_dim: int = 64,
        task_skill_adj: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_skills = num_skills
        self.num_tasks = num_tasks
        self.embed_dim = embed_dim

        self.skill_embeddings = nn.Embedding(num_skills, embed_dim)
        self.task_embeddings = nn.Embedding(num_tasks, embed_dim)
        self.student_proj = nn.Linear(num_skills, embed_dim)

        if task_skill_adj is None:
            task_skill_adj = torch.eye(num_tasks, num_skills)
        self.register_buffer("task_skill_adj", task_skill_adj)

    def forward(self, skill_vector: torch.Tensor) -> torch.Tensor:
        # skill_vector: (batch, num_skills)
        skill_weights = self.skill_embeddings.weight  # (num_skills, embed_dim)
        task_weights = self.task_embeddings.weight  # (num_tasks, embed_dim)
        task_agg = torch.matmul(self.task_skill_adj, skill_weights)  # (num_tasks, embed_dim)
        task_repr = task_weights + task_agg

        student_embed = self.student_proj(skill_vector)  # (batch, embed_dim)
        scores = torch.matmul(student_embed, task_repr.t())  # (batch, num_tasks)
        return scores

    def recommend_topk_tasks(self, skill_vector: torch.Tensor, k: int = 5) -> torch.Tensor:
        scores = self.forward(skill_vector)
        _, indices = torch.topk(scores, k, dim=-1)
        return indices


def binary_cross_entropy_with_logits(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return nn.functional.binary_cross_entropy_with_logits(scores, labels)


class DummyInteractionDataset(Dataset):
    def __init__(self, num_samples: int, num_skills: int, num_tasks: int) -> None:
        self.num_samples = num_samples
        self.num_skills = num_skills
        self.num_tasks = num_tasks

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        del idx
        skill_vector = torch.rand(self.num_skills)
        task_labels = torch.randint(low=0, high=2, size=(self.num_tasks,), dtype=torch.float)
        return skill_vector, task_labels


def train_recommender(
    model: SkillTaskRecommender,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 1,
) -> None:
    model.to(device)
    model.train()
    for epoch in range(num_epochs):
        for skill_vector, labels in dataloader:
            skill_vector = skill_vector.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            scores = model(skill_vector)
            loss = binary_cross_entropy_with_logits(scores, labels)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{num_epochs} - loss: {loss.item():.4f}")


if __name__ == "__main__":
    NUM_SKILLS = 10
    NUM_TASKS = 6
    BATCH_SIZE = 4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_skill_adj = torch.rand(NUM_TASKS, NUM_SKILLS)
    model = SkillTaskRecommender(num_skills=NUM_SKILLS, num_tasks=NUM_TASKS, embed_dim=32, task_skill_adj=task_skill_adj)

    dataset = DummyInteractionDataset(num_samples=12, num_skills=NUM_SKILLS, num_tasks=NUM_TASKS)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.to(DEVICE)

    topk = model.recommend_topk_tasks(torch.rand(1, NUM_SKILLS).to(DEVICE), k=3)
    print("Top-3 tasks for a random student skill vector:", topk.cpu().tolist())

    train_recommender(model, dataloader, optimizer, device=DEVICE, num_epochs=1)

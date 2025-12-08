"""Text to skill vector model with graph regularization."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


class Text2SkillModel(nn.Module):
    """Encode text into multi-skill logits with a pretrained encoder."""

    def __init__(self, num_skills: int, pretrained_model_name: str = "bert-base-chinese") -> None:
        super().__init__()
        self.num_skills = num_skills
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        hidden_size = getattr(self.encoder.config, "hidden_size", 768)
        self.classifier = nn.Linear(hidden_size, num_skills)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]  # CLS token representation
        return self.classifier(pooled)


def graph_regularization(pred_scores: torch.Tensor, laplacian: torch.Tensor) -> torch.Tensor:
    """Simple Laplacian regularization for predicted skill scores."""

    # pred_scores: (batch, num_skills), laplacian: (num_skills, num_skills)
    scores = pred_scores
    lap = laplacian
    reg = torch.einsum("bi,ij,bj->b", scores, lap, scores)
    return reg.mean()


@dataclass
class TextBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


class DummyTextDataset(Dataset):
    def __init__(self, tokenizer: AutoTokenizer, num_samples: int, num_skills: int, seq_length: int = 16) -> None:
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.num_skills = num_skills
        self.seq_length = seq_length

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> TextBatch:
        del idx
        input_ids = torch.randint(low=0, high=self.tokenizer.vocab_size, size=(self.seq_length,))
        attention_mask = torch.ones_like(input_ids)
        labels = torch.randint(low=0, high=2, size=(self.num_skills,), dtype=torch.float)
        return TextBatch(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def collate_fn(batch: Iterable[TextBatch]) -> TextBatch:
    input_ids = torch.stack([item.input_ids for item in batch])
    attention_mask = torch.stack([item.attention_mask for item in batch])
    labels = torch.stack([item.labels for item in batch])
    return TextBatch(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def train_text2skill(
    model: Text2SkillModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    laplacian: torch.Tensor,
    device: torch.device,
    num_epochs: int = 1,
    lambda_graph: float = 0.1,
) -> None:
    criterion = nn.BCEWithLogitsLoss()
    model.to(device)
    laplacian = laplacian.to(device)

    model.train()
    for epoch in range(num_epochs):
        for batch in dataloader:
            input_ids = batch.input_ids.to(device)
            attention_mask = batch.attention_mask.to(device)
            labels = batch.labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss_main = criterion(logits, labels)
            loss_graph = graph_regularization(logits, laplacian)
            loss = loss_main + lambda_graph * loss_graph
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{num_epochs} - loss: {loss.item():.4f}")


if __name__ == "__main__":
    NUM_SKILLS = 8
    BATCH_SIZE = 2
    NUM_SAMPLES = 6
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
    dataset = DummyTextDataset(tokenizer=tokenizer, num_samples=NUM_SAMPLES, num_skills=NUM_SKILLS)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    model = Text2SkillModel(num_skills=NUM_SKILLS)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    laplacian = torch.eye(NUM_SKILLS)

    train_text2skill(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        laplacian=laplacian,
        device=DEVICE,
        num_epochs=1,
        lambda_graph=0.05,
    )

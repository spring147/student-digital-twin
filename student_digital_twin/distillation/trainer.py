"""Multi-signal distillation trainer for student digital twin."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


class StudentTutorModel(nn.Module):
    def __init__(self, num_skills: int, num_tasks: int, pretrained_model_name: str = "bert-base-chinese", vocab_size: int = 30522) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        hidden_size = getattr(self.encoder.config, "hidden_size", 768)

        self.skill_head = nn.Linear(hidden_size, num_skills)
        self.task_head = nn.Linear(hidden_size, num_tasks)
        self.text_head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        encoder_outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = encoder_outputs.last_hidden_state[:, 0]

        skill_logits = self.skill_head(pooled)
        task_logits = self.task_head(pooled)

        if decoder_input_ids is None:
            decoder_hidden = pooled
        else:
            # Simple representation reuse: use CLS for all decoder positions.
            decoder_hidden = pooled.unsqueeze(1).expand(-1, decoder_input_ids.size(1), -1)
        logits_text = self.text_head(decoder_hidden)

        return {
            "skill_logits": skill_logits,
            "task_logits": task_logits,
            "logits_text": logits_text,
        }


class MultiSignalDistillationDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer: AutoTokenizer, max_length: int, num_skills: int, num_tasks: int) -> None:
        self.examples: List[Dict] = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_skills = num_skills
        self.num_tasks = num_tasks

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        encoded = self.tokenizer(
            example["input_text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        decoder = self.tokenizer(
            example.get("teacher_explanation", ""),
            truncation=True,
            padding="max_length",
            max_length=self.max_length // 2,
            return_tensors="pt",
        )
        teacher_skill = torch.tensor(example.get("teacher_skill_probs", [0.0] * self.num_skills), dtype=torch.float)
        teacher_task = torch.tensor(example.get("teacher_task_probs", [0.0] * self.num_tasks), dtype=torch.float)

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "teacher_skill_probs": teacher_skill,
            "teacher_task_probs": teacher_task,
            "decoder_input_ids": decoder["input_ids"].squeeze(0),
        }


def create_dataloader(
    jsonl_path: str,
    tokenizer: AutoTokenizer,
    batch_size: int,
    max_length: int,
    num_skills: int,
    num_tasks: int,
) -> DataLoader:
    dataset = MultiSignalDistillationDataset(
        jsonl_path=jsonl_path,
        tokenizer=tokenizer,
        max_length=max_length,
        num_skills=num_skills,
        num_tasks=num_tasks,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def compute_multisignal_loss(outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0) -> torch.Tensor:
    skill_logits = outputs["skill_logits"]
    task_logits = outputs["task_logits"]
    logits_text = outputs["logits_text"]

    teacher_skill = batch["teacher_skill_probs"].to(skill_logits.device)
    teacher_task = batch["teacher_task_probs"].to(task_logits.device)
    decoder_input_ids = batch["decoder_input_ids"].to(logits_text.device)

    skill_loss = nn.functional.kl_div(
        nn.functional.log_softmax(skill_logits, dim=-1),
        nn.functional.softmax(teacher_skill, dim=-1),
        reduction="batchmean",
    )
    task_loss = nn.functional.kl_div(
        nn.functional.log_softmax(task_logits, dim=-1),
        nn.functional.softmax(teacher_task, dim=-1),
        reduction="batchmean",
    )

    vocab_size = logits_text.size(-1)
    text_loss = nn.functional.cross_entropy(
        logits_text.view(-1, vocab_size),
        decoder_input_ids.view(-1),
        ignore_index=0,
    )

    return alpha * skill_loss + beta * task_loss + gamma * text_loss


def train_distillation(
    jsonl_path: str,
    num_skills: int,
    num_tasks: int,
    pretrained_model_name: str = "bert-base-chinese",
    output_dir: str = "./checkpoints/student_tutor",
    batch_size: int = 8,
    lr: float = 5e-5,
    num_epochs: int = 3,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    max_length: int = 256,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
    dataloader = create_dataloader(
        jsonl_path=jsonl_path,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        num_skills=num_skills,
        num_tasks=num_tasks,
    )

    model = StudentTutorModel(num_skills=num_skills, num_tasks=num_tasks, pretrained_model_name=pretrained_model_name, vocab_size=tokenizer.vocab_size)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    model.train()
    for epoch in range(num_epochs):
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)

            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
            )
            loss = compute_multisignal_loss(outputs, batch, alpha=alpha, beta=beta, gamma=gamma)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{num_epochs} - loss: {loss.item():.4f}")
        torch.save(model.state_dict(), output_dir_path / f"student_tutor_epoch{epoch + 1}.pt")


if __name__ == "__main__":
    SAMPLE_JSONL = "data/teacher_distill_samples.jsonl"
    if Path(SAMPLE_JSONL).exists():
        train_distillation(
            jsonl_path=SAMPLE_JSONL,
            num_skills=12,
            num_tasks=10,
            num_epochs=1,
            batch_size=2,
        )
    else:
        print(f"Sample data not found at {SAMPLE_JSONL}, please prepare a jsonl file to run the demo.")

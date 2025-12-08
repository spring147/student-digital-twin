# 学生数字孪生体（Student Digital Twin）

面向高职学生的数字孪生体基础骨架，包含技能画像（文本 → 技能向量）、实训任务推荐（技能 → 任务）以及多信号知识蒸馏训练示例。

## 目录结构

```
student_digital_twin/
  __init__.py
  text2skill/
    __init__.py
    model.py
  task_recommender/
    __init__.py
    model.py
  distillation/
    __init__.py
    trainer.py
README_student_digital_twin.md
```

## 模块简介
- **text2skill**：基于预训练文本编码器的图约束多标签模型，将文本映射到技能向量，并包含图拉普拉斯正则示例。
- **task_recommender**：技能图谱引导的任务推荐网络，融合技能嵌入与任务-技能邻接矩阵，输出推荐得分与 Top-K 任务。
- **distillation**：多信号知识蒸馏训练脚本，联合技能、任务与文本解释信号，展示共享编码器 + 多头输出的训练流程。

## 运行示例
在仓库根目录运行以下命令，分别启动三个子模块的演示脚本（均使用随机/占位数据）：

- `python -m student_digital_twin.text2skill.model`
- `python -m student_digital_twin.task_recommender.model`
- `python -m student_digital_twin.distillation.trainer`

三者均自动检测 GPU（若可用则使用 CUDA），可作为后续开发的起点。

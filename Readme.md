# LLM Domain Fine-Tuning Pipeline

> End-to-end LLM fine-tuning pipeline using QLoRA + HuggingFace PEFT on LLaMA 3.1 (8B) — with experiment tracking, serving endpoint, and hallucination evaluation.

---

## Overview

This project builds a complete fine-tuning pipeline for large language models on domain-specific instruction datasets. It uses **QLoRA (4-bit quantisation)** via BitsAndBytes and **HuggingFace PEFT (LoRA adapters)** to efficiently fine-tune **LLaMA 3.1 (8B)** on consumer-grade hardware, with **Unsloth** for 2x faster training throughput.

The pipeline covers everything from dataset preparation to model serving:

```
Dataset → Preprocessing → QLoRA Fine-Tuning → Evaluation → FastAPI Serving
                                   ↓
                        Weights & Biases Tracking
```

---

## Features

- **QLoRA (4-bit)** fine-tuning with BitsAndBytes for memory-efficient training
- **LoRA adapters** via HuggingFace PEFT — only ~1% of parameters trained
- **Unsloth** integration for up to 2x faster training with lower VRAM usage
- **Weights & Biases** experiment tracking — loss curves, eval metrics, run comparison
- **Hallucination evaluation** — comparing fine-tuned model vs base model on held-out eval set
- **FastAPI serving endpoint** — load adapter and serve completions via REST API
- **Fully containerised** with Docker for reproducible training and deployment

---

## Tech Stack

| Component | Tool |
|---|---|
| Base Model | LLaMA 3.1 (8B) |
| Fine-Tuning Method | QLoRA (4-bit) + LoRA |
| PEFT Library | HuggingFace PEFT |
| Quantisation | BitsAndBytes |
| Speed Optimisation | Unsloth |
| Experiment Tracking | Weights & Biases |
| Serving | FastAPI |
| Containerisation | Docker |
| Language | Python 3.10+ |

---

## Project Structure

```
llm-finetune-pipeline/
├── data/
│   ├── raw/                  # Raw instruction dataset
│   └── processed/            # Preprocessed training data
├── train/
│   ├── finetune.py           # Main QLoRA training script
│   ├── config.yaml           # Training hyperparameters
│   └── dataset.py            # Dataset loading and formatting
├── eval/
│   ├── evaluate.py           # Hallucination eval vs base model
│   └── metrics.py            # Evaluation metrics
├── serve/
│   ├── app.py                # FastAPI serving endpoint
│   └── inference.py          # Load adapter + run inference
├── Dockerfile                # Container for training + serving
├── docker-compose.yml        # Multi-service compose
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- CUDA-enabled GPU (16GB+ VRAM recommended for 8B model)
- Docker (optional)

### Installation

```bash
git clone https://github.com/sanyamj-081/LLM-Finetune-Pipeline
cd LLM-Finetune-Pipeline
pip install -r requirements.txt
```

### Training

```bash
python train/finetune.py --config train/config.yaml
```

Training config (`config.yaml`):
```yaml
model_name: "meta-llama/Meta-Llama-3.1-8B"
load_in_4bit: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
max_seq_length: 2048
num_train_epochs: 3
per_device_train_batch_size: 2
learning_rate: 2e-4
```

### Evaluation

```bash
python eval/evaluate.py --base_model meta-llama/Meta-Llama-3.1-8B \
                         --finetuned_model ./outputs/adapter
```

Evaluates hallucination rate on held-out set and logs results to Weights & Biases.

### Serving

```bash
uvicorn serve.app:app --host 0.0.0.0 --port 8000
```

Or with Docker:

```bash
docker-compose up --build
```

**API endpoint:**
```bash
POST /generate
{
  "prompt": "Your instruction here",
  "max_tokens": 512
}
```

---

## Experiment Tracking

All training runs are tracked on **Weights & Biases**:
- Training/validation loss curves
- Eval metrics (BLEU, ROUGE, hallucination rate)
- Hyperparameter comparison across runs
- GPU memory and throughput logs

---

## Results

| Metric | Base Model | Fine-Tuned Model |
|---|---|---|
| Hallucination Rate (eval set) | baseline | in progress |
| Domain Accuracy | baseline | in progress |
| Avg Inference Latency | - | - |

> **Note:** This project is currently in active development. Results will be updated as training runs complete.

---

## Status

🚧 **Work in Progress** — Pipeline is being built and evaluated. Star/watch the repo for updates.

- [x] Project structure setup
- [x] QLoRA training script
- [x] Weights & Biases integration
- [ ] Evaluation framework complete
- [ ] FastAPI serving endpoint
- [ ] Docker containerisation
- [ ] Final results

---

## Author

**Sanyam Jain** — AI/ML Engineer  
[LinkedIn](https://linkedin.com/in/sanyamjain081) · [GitHub](https://github.com/sanyamj-081) · [Email](mailto:sanyamj081@gmail.com)

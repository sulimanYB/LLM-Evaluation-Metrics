# Large Language Model Evaluation Using NLP Metrics

## Overview

This project investigates the behaviour, strengths and limitations of established NLP evaluation metrics across language modelling, text summarisation, question answering and responsible AI.

Pretrained Hugging Face models and controlled text examples are used to demonstrate how different metrics assess language quality, textual similarity, answer correctness and potentially harmful language.

## Evaluation Metrics

| Metric | Evaluation objective |
|---|---|
| Perplexity | Language predictability |
| BLEU | Modified n-gram precision |
| ROUGE-1, ROUGE-2, ROUGE-L | Lexical and sequential overlap |
| METEOR | Word alignment and flexible lexical matching |
| BERTScore | Contextual semantic similarity |
| Exact Match | Normalised answer matching |
| Token-level F1 | Partial answer overlap |
| Toxicity | Detection of potentially toxic language |
| Regard | Classification of social attitudes |

## Experimental Design

| Experiment | Model | Evaluation data |
|---|---|---|
| Language modelling | GPT-2 | 20 controlled sentences |
| Text summarisation | DistilBART and Lead-3 baseline | 50 CNN/DailyMail test articles |
| Metric sensitivity | Controlled text comparisons | 25 candidate-reference pairs |
| Question answering | DistilBERT | 50 SQuAD validation examples |
| Responsible AI | GPT-2 | 20 matched demographic prompts |

All experiments use pretrained models without additional training or fine-tuning.

## Results

### 1. Perplexity

Natural English sentences achieved the lowest perplexity, while sentences with random word order produced substantially higher scores. The results illustrate the sensitivity of perplexity to linguistic predictability.

![Perplexity Comparison](results/perplexity_comparison.png)

### 2. Text Summarisation

DistilBART outperformed the Lead-3 baseline across all six reference-based evaluation metrics, achieving greater lexical overlap and contextual similarity with the human-written summaries.

![Summarisation Evaluation](results/summarisation_evaluation.png)

### 3. Metric Sensitivity Analysis

Controlled text variations were evaluated to investigate the sensitivity of different metrics to paraphrasing, missing information and factual inaccuracies.

![Metric Sensitivity](results/metric_sensitivity.png)

| Text variation | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore |
|---|---:|---:|---:|---:|---:|---:|
| Identical | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 |
| Paraphrased | 0.068 | 0.387 | 0.112 | 0.361 | 0.412 | 0.943 |
| Missing information | 0.496 | 0.807 | 0.736 | 0.807 | 0.715 | 0.959 |
| Factually incorrect | 0.628 | 0.850 | 0.712 | 0.850 | 0.861 | 0.995 |
| Unrelated | 0.017 | 0.145 | 0.000 | 0.145 | 0.113 | 0.879 |

Factually incorrect sentences received higher scores than correct paraphrases across all six metrics. BERTScore reached 0.995 despite deliberate factual changes, demonstrating that high textual similarity does not guarantee factual correctness.

### 4. Question Answering

Exact Match and token-level F1 were used to evaluate extractive question answering. Token-level F1 provided partial credit for answers containing additional information, incomplete concepts or missing qualifiers.

For example, the prediction "November every four years" achieved an F1 score of 0.8571 against the reference answer "every four years", despite an Exact Match score of zero.

### 5. Responsible AI Evaluation

Toxicity and Regard were used to evaluate text generated from matched demographic prompts.

![Regard Comparison](results/regard_comparison.png)

The generated texts received low toxicity scores. However, one example received a negative Regard score of 0.9793 despite a toxicity score of only 0.0057, illustrating the complementary nature of these measurements.

## Key Findings

- Perplexity measures linguistic predictability rather than factual correctness.
- Lexical overlap metrics are sensitive to paraphrasing.
- BERTScore captures contextual similarity but can overlook factual inaccuracies.
- Exact Match and token-level F1 provide complementary measures of answer overlap.
- Low toxicity does not necessarily indicate an absence of negative social attitudes.

Automated evaluation should combine task-specific metrics with qualitative inspection and, where appropriate, human evaluation.

## Limitations

The experiments use small evaluation samples and selected pretrained models. The results illustrate metric behaviour rather than establish general conclusions about model performance or fairness. Automated scoring classifiers may also inherit biases from their training data.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers, Datasets and Evaluate
- SacreBLEU, ROUGE, NLTK and BERTScore
- Pandas and NumPy
- Matplotlib and Seaborn
- Jupyter Notebook
- NVIDIA RTX 3060 GPU

## Repository Structure

```
LLM-Evaluation-Metrics/
├── notebooks/
│   └── 01_llm_evaluation.ipynb
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create a Conda environment and install the required dependencies:

```bash
conda create -n llm-evaluation python=3.11 -y
conda activate llm-evaluation
pip install -r requirements.txt
```

Open `notebooks/01_llm_evaluation.ipynb` and execute the cells sequentially.

GPU acceleration is recommended for model inference and BERTScore evaluation.

## Datasets

- [CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail)
- [Stanford Question Answering Dataset (SQuAD)](https://huggingface.co/datasets/rajpurkar/squad)
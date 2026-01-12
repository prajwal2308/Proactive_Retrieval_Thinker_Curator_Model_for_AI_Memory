# LoCoMo Evaluation Module

This module contains the evaluation framework for testing our Thinker-Curator memory system against the LoCoMo benchmark.

## Quick Start

1. **Clone LoCoMo repository**:
   ```bash
   cd /Users/prajwal.srinivas238/ML_FinalProject
   git clone https://github.com/snap-research/locomo.git
   ```

2. **Start backend server**:
   ```bash
   cd ML-Project--CS535/backend
   uvicorn app.main:app --reload --port 8000
   ```

3. **Run evaluation**:
   ```bash
   python evaluation/locomo_evaluator.py
   ```

## Files

- `locomo_evaluator.py`: Main evaluation script
- `results/`: Directory for evaluation results (JSON and markdown reports)

## Metrics Evaluated

- **QA Accuracy**: Fraction of correct answers
- **Recall@15**: Fraction of ground-truth evidence in top-15 retrieved memories
- **F1 Score**: Harmonic mean of precision and recall
- **Token Efficiency**: Average tokens per query
- **Latency**: Average response time

## Results

Results are saved to:
- `results/locomo_results_<timestamp>.json`: Full evaluation data
- `results/locomo_report_<timestamp>.md`: Human-readable report

## References

- [LoCoMo GitHub](https://github.com/snap-research/locomo)
- [LoCoMo Paper](https://snap-research.github.io/locomo/)
- [Mem0 Research](https://mem0.ai/research)

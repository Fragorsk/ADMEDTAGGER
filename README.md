# ADMEDTAGGER: an annotation framework for distillation of expert knowledge for the Polish medical language

## Installation

### Python virtual environment
```sh
python3 -m venv venv
source venv/bin/activate
```

### Package installation
```sh
pip install -r requirements.txt
```

## Launching experiments

### LLM's preannotating
```sh
python3 llama3_medtager.py
```

### BERT models training
```sh
python3 medtager_trainer.py
```

or running the training of all models for all clinical categories:

```sh
python3 run_experiments.py
```

### Inferences measurements
```sh
python3 measure_inferene.py
```

### Calculating confidence intervals and running non-parametric tests
```sh
python3 stats.py
```

### Evaluating BERT classifiers on test dataset
```sh
python3 evaluate_models.py
```
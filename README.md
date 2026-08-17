# CNN-image-classification

A command-line tool for training and fine-tuning CNN classifiers using either classic gradient-based optimizers or evolutionary/metaheuristic methods.

## Features

- Interactive CLI to pick a model architecture and optimization method
- Resume training from an existing checkpoint, or start fresh
- Automatic layer freezing for evolutionary methods, with an option to unfreeze the last layer for fine-tuning
- Checkpoint saving with test accuracy recorded in the filename/metadata

## Supported Models

- `BaselineModel`
- `ResNet20`
- `EfficientNet_Tiny`

## Supported Optimization Methods

- `SteepestDescent`
- `Adam`
- `DifferentialEvolution`
- `GeneticAlgorithm`
- `JADE`

## Requirements

- Python 3.x
- [PyTorch](https://pytorch.org/) (`torch`)

```bash
pip install torch
```

> Note: `Checkpoint.py` and `freeze.py` may pull in additional dependencies (e.g. `torchvision`) — add those here once confirmed.

## Usage

```bash
python main.py
```

### Starting a new training run

1. Select a model from the list
2. Select an optimization method from the list
3. Enter epochs, batch size, learning rate, and momentum (weight decay is fixed at `5e-4`)
4. Training runs, then the model is saved as a checkpoint with its test accuracy

### Resuming from a checkpoint

If a checkpoint is found on startup, you'll be prompted to load it:

1. Confirm with `y` to load
2. Select a method to continue optimizing with
3. If using an evolutionary method (`DifferentialEvolution`, `GeneticAlgorithm`, `JADE`), choose whether to unfreeze the last layer for fine-tuning or keep the backbone frozen
4. Choose to `(t)`rain for additional epochs, or `(r)`un a test-only pass

## Default Hyperparameters (when resuming from a checkpoint)

| Method | Epochs | Batch Size | Learning Rate | Momentum | Weight Decay |
|---|---|---|---|---|---|
| SteepestDescent | 10 | 128 | 0.1 | 0.0 | 5e-4 |
| Adam | 10 | 128 | 1e-4 | 0.0 | 5e-4 |
| DifferentialEvolution | 10 | 128 | 0.1 | 0.9 | 5e-4 |
| GeneticAlgorithm | 10 | 128 | 0.1 | 0.9 | 5e-4 |
| JADE | 10 | 128 | 0.1 | 0.9 | 5e-4 |

## License

_Add a license here (e.g. MIT) if this is going to be shared publicly._

import torch
import numpy as np
from tqdm import tqdm
import random


class DifferentialEvolution:
    def __init__(self, model, train_loader, test_loader, epochs,
                 pop_size=15, bounds=(-0.5, 0.5)):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.pop_size = pop_size
        self.bounds = bounds

        # Device placement
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Trainable (unfrozen) parameters — typically last layer
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.param_shapes = [p.shape for p in self.params]
        self.param_sizes = [p.numel() for p in self.params]
        self.total_params = sum(self.param_sizes)

        self.history = []

    def set_model_weights(self, flat_weights: torch.Tensor):
        idx = 0
        with torch.no_grad():
            for p, shape, size in zip(self.params, self.param_shapes, self.param_sizes):
                slice_ = flat_weights[idx:idx + size].view(shape)
                p.data.copy_(slice_)
                idx += size

    def eval_cnn_lastlayer(self, vec: torch.Tensor) -> float:
        self.set_model_weights(vec)
        correct, total = 0, 0
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(inputs)
                preds = outputs.argmax(dim=1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()
        acc = correct / total
        return -acc  # minimize

    def _rand_distinct_indices(self, n, exclude=None, k=3):
        pool = list(range(n))
        if exclude is not None:
            pool.remove(exclude)
        return random.sample(pool, k)

    def train(self):
        low, high = self.bounds
        pop = [torch.empty(self.total_params, device=self.device).uniform_(low, high)
               for _ in range(self.pop_size)]
        fitness = [self.eval_cnn_lastlayer(ind) for ind in pop]

        F = 0.6
        CR = 0.7

        for gen in range(self.epochs):
            new_pop = []
            new_fit = []

            for i in range(self.pop_size):
                x_i = pop[i]

                a_idx, b_idx, c_idx = self._rand_distinct_indices(self.pop_size, exclude=i, k=3)
                a, b, c = pop[a_idx], pop[b_idx], pop[c_idx]
                mutant = a + F * (b - c)

                jrand = random.randint(0, self.total_params - 1)
                mask = (torch.rand(self.total_params, device=self.device) < CR)
                mask[jrand] = True
                trial = torch.where(mask, mutant, x_i)

                trial = torch.clamp(trial, low, high)

                f_trial = self.eval_cnn_lastlayer(trial)
                if f_trial <= fitness[i]:
                    new_pop.append(trial)
                    new_fit.append(f_trial)
                else:
                    new_pop.append(x_i)
                    new_fit.append(fitness[i])

            pop, fitness = new_pop, new_fit

            best_acc = -min(fitness)
            self.history.append(best_acc)
            print(f" Generation {gen + 1}/{self.epochs} finished with accuracy {best_acc:.4f}")

        best_idx = min(range(self.pop_size), key=lambda idx: fitness[idx])
        best_vec = pop[best_idx]
        best_acc = -fitness[best_idx]
        self.set_model_weights(best_vec)
        print(f"\n Best accuracy found by DE: {best_acc:.4f}")
        return (None, best_acc)



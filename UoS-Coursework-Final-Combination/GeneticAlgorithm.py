import torch
import random
from tqdm import tqdm


class GeneticAlgorithm:
    def __init__(self, model, test_loader, epochs, pop_size=20,
                 cross_rate=0.9, mut_rate=0.2, mut_std=0.1):
        self.model = model
        self.test_loader = test_loader
        self.epochs = epochs
        self.pop_size = pop_size
        self.cross_rate = cross_rate
        self.mut_rate = mut_rate
        self.mut_std = mut_std

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Only evolve trainable parameters (typically last layer if backbone is frozen)
        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.param_shapes = [p.shape for p in self.trainable_params]
        self.dim = sum(p.numel() for p in self.trainable_params)

        # Store best accuracy per generation for analysis
        self.history = []

    def _get_params_vector(self):
        return torch.cat([p.data.view(-1) for p in self.trainable_params])

    def fitness(self, candidate_vec):
        idx = 0
        for p, shape in zip(self.trainable_params, self.param_shapes):
            p.data.copy_(candidate_vec[idx:idx + p.numel()].view(shape))
            idx += p.numel()

        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, preds = outputs.max(1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()
        return correct / total

    def train(self):
        # Initialize population
        pop = [self._get_params_vector() + 0.1 * torch.randn(self.dim, device=self.device)
               for _ in range(self.pop_size)]

        for gen in range(self.epochs):
            fits = []
            gen_pbar = tqdm(
                total=self.pop_size,
                desc=f"Generation {gen + 1}/{self.epochs}",
                unit="candidate",
                bar_format='{l_bar}{bar}| {n:.2f}/{total:.2f} [{percentage:3.1f}%]',
                dynamic_ncols=True
            )

            for candidate in pop:
                n_batches = len(self.test_loader)
                candidate_acc = 0

                for images, labels in self.test_loader:
                    images, labels = images.to(self.device), labels.to(self.device)

                    # Copy candidate weights into model
                    idx = 0
                    for p, shape in zip(self.trainable_params, self.param_shapes):
                        p.data.copy_(candidate[idx:idx + p.numel()].view(shape))
                        idx += p.numel()

                    self.model.eval()
                    with torch.no_grad():
                        outputs = self.model(images)
                        _, preds = outputs.max(1)
                        candidate_acc += (preds == labels).sum().item() / labels.size(0)

                    # Update bar by fraction of a candidate
                    gen_pbar.update(1 / n_batches)
                    gen_pbar.refresh()

                candidate_acc /= n_batches
                fits.append(candidate_acc)

            gen_pbar.close()

            # Selection: keep top half
            sorted_pop = [p for f, p in sorted(zip(fits, pop), key=lambda x: x[0], reverse=True)]
            pop = sorted_pop[:self.pop_size // 2]

            # Reproduce until population is full
            while len(pop) < self.pop_size:
                p1, p2 = random.sample(pop, 2)
                if random.random() < self.cross_rate:
                    cut = random.randint(1, self.dim - 1)
                    child = torch.cat([p1[:cut], p2[cut:]])
                else:
                    child = p1.clone()

                if random.random() < self.mut_rate:
                    child += self.mut_std * torch.randn(self.dim, device=self.device)

                pop.append(child)

            # Track best accuracy this generation
            best_acc = max(fits)
            self.history.append(best_acc)
            print(f" Generation {gen + 1}/{self.epochs} best accuracy: {best_acc * 100:.2f}%")

        # Final evaluation of population
        final_fits = [self.fitness(p) for p in pop]
        best_idx = final_fits.index(max(final_fits))
        best_vec = pop[best_idx]

        # Load best vector into model
        idx = 0
        for p, shape in zip(self.trainable_params, self.param_shapes):
            p.data.copy_(best_vec[idx:idx + p.numel()].view(shape))
            idx += p.numel()

        final_acc = max(final_fits)
        print(f"\nFinal GA Test Accuracy: {final_acc * 100:.2f}%")
        return final_acc * 100



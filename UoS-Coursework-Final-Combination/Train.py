import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import StepLR
from typing import Optional
from tqdm import tqdm
import os

from DifferentialEvolution import DifferentialEvolution
from JADE import JADE
from GeneticAlgorithm import GeneticAlgorithm

# Import get_model from models (to avoid circular import with Checkpoint)
from ResNet import ResNet20
from EfficientNet import EfficientNet_Tiny
from BaselineModel import BaselineModel

MODELS = {
    "ResNet20": ResNet20,
    "EfficientNet_Tiny": EfficientNet_Tiny,
    "BaselineModel": BaselineModel
}

def get_model(model_name):
    return MODELS[model_name]()

# CIFAR-10 dataset loading
def get_cifar10_loaders(batch_size=128):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)

    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)

    return trainloader, testloader

class Train:
    def __init__(self, model_name, epochs, batch_size, learning_rate, momentum, weight_decay):
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay

        self.model = get_model(model_name)
        # Device selection: MPS (Mac) > CUDA > CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print(f"Using device: {self.device}")
        self.model.to(self.device)
        
        self.trainloader, self.testloader = get_cifar10_loaders(batch_size)
        self.criterion = nn.CrossEntropyLoss()
        # Base attributes to satisfy type-checkers and provide sensible defaults
        self.optimizer: Optional[optim.Optimizer] = None
        # `method_name` used by some trainers when saving files; default to class name
        self.method_name: str = self.__class__.__name__

    def train_epoch(self, epoch):
        """Train for one epoch with progress bar"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.trainloader, desc=f'Epoch {epoch}/{self.epochs}')
        for inputs, targets in pbar:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/(total/len(targets)):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        train_loss = running_loss / len(self.trainloader)
        train_acc = 100. * correct / total
        return train_loss, train_acc

    def test(self):
        """Evaluate the model on test set with progress bar"""
        self.model.eval()
        test_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.testloader, desc='Testing'):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        accuracy = 100. * correct / total
        avg_loss = test_loss / len(self.testloader)
        return avg_loss, accuracy

    def train(self) -> float:
        """Train the model and return final test accuracy as a float.
        Subclasses must override this method and return the final accuracy.
        """
        raise NotImplementedError("Subclasses must implement train() and return final accuracy as float")

class TrainSteepestDescent(Train):
    def __init__(self, model_name, epochs, batch_size, learning_rate, momentum, weight_decay):
        super().__init__(model_name, epochs, batch_size, learning_rate, momentum, weight_decay)
        self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, 
                                 momentum=0.0, weight_decay=weight_decay)  # No momentum for steepest descent

    def train(self):
        best_acc = 0.0
        
        for epoch in range(1, self.epochs + 1):
            # Train with progress bar
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Test with progress bar
            test_loss, test_acc = self.test()
            
            print(f'Epoch {epoch}/{self.epochs}:')
            print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'  Test Loss:  {test_loss:.4f}, Test Acc:  {test_acc:.2f}%')
            print(f'  Learning Rate: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # Save best model
            if test_acc > best_acc:
                best_acc = test_acc
                print(f'  *** New best model saved with accuracy: {best_acc:.2f}% ***')
            print()
            
        final_acc = self.test()[1]
        print(f'Final Test Accuracy: {final_acc:.2f}%')
        return final_acc

class TrainAdam(Train):
    def __init__(self, model_name, epochs, batch_size, learning_rate, momentum, weight_decay):
        super().__init__(model_name, epochs, batch_size, learning_rate, momentum, weight_decay)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = StepLR(self.optimizer, step_size=50, gamma=0.1)

    def train(self):
        best_acc = 0.0
        
        for epoch in range(1, self.epochs + 1):

            train_loss, train_acc = self.train_epoch(epoch)
            test_loss, test_acc = self.test()
            self.scheduler.step()
            
            print(f'Epoch {epoch}/{self.epochs}:')
            print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'  Test Loss:  {test_loss:.4f}, Test Acc:  {test_acc:.2f}%')
            print(f'  Learning Rate: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            if test_acc > best_acc:
                best_acc = test_acc
                os.makedirs('save', exist_ok=True)
                filepath = os.path.join('save', f"{self.model_name.lower()}_{self.method_name.lower()}_best.pth")
                torch.save(self.model.state_dict(), filepath)
                print(f'  *** New best model saved with accuracy: {best_acc:.2f}% ***')
            print()

        final_acc = self.test()[1]
        print(f'Final Test Accuracy: {final_acc:.2f}%')
        return final_acc


class TrainGeneticAlgorithm(Train):
    def __init__(self, model_name, epochs, batch_size, learning_rate, momentum, weight_decay):
        super().__init__(model_name, epochs, batch_size, learning_rate, momentum, weight_decay)

        # Robust device selection (keep consistent with other evolutionary methods)
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.model.to(self.device)

        # Use testloader only for GA fitness (backbone should already be frozen externally)
        _, self.testloader = get_cifar10_loaders(batch_size)

    def train(self):
        print(f"\nStarting Genetic Algorithm training...")

        ga = GeneticAlgorithm(
            model=self.model,
            test_loader=self.testloader,
            epochs=self.epochs,
            pop_size=20,
            cross_rate=0.9,
            mut_rate=0.2,
            mut_std=0.1
        )

        final_acc = ga.train()

        # Expose GA history for analysis scripts if needed
        self.history = ga.history

        print(f"\nFinal Test Accuracy after Genetic Algorithm: {final_acc:.2f}%")
        return final_acc

class TrainDifferentialEvolution(Train):
    def __init__(self, model_name, epochs, batch_size, learning_rate, momentum, weight_decay):
        super().__init__(model_name, epochs, batch_size, learning_rate, momentum, weight_decay)

    def train(self):
        print(f"\nStarting Differential Evolution... \n")

        de = DifferentialEvolution(
            self.model,
            self.trainloader,   # evolve on training data
            self.testloader,    # keep testloader for evaluation
            self.epochs,
            pop_size=15,
            bounds=(-0.5, 0.5)
        )

        best_acc = 0.0
        pbar = tqdm(total=de.epochs, desc="Differential Evolution", unit="gen")

        _, final_acc = de.train()   # returns (None, best_acc_fraction)

        self.history = de.history

        for gen, acc in enumerate(de.history, start=1):
            acc_percent = acc * 100.0
            pbar.update(1)
            pbar.set_postfix({'gen_acc': f'{acc_percent:.2f}%', 'best_acc': f'{best_acc:.2f}%'})
            if acc_percent > best_acc:
                best_acc = acc_percent
                print(f"  *** New best model at Generation {gen}: {best_acc:.2f}% ***")

        pbar.close()
        print(f"\n Final Test Accuracy after DE: {best_acc:.2f}%")
        return best_acc

class TrainCMAES(Train):
    def __init__(self, model_name, epochs, batch_size, learning_rate, momentum, weight_decay):
        super().__init__(model_name, epochs, batch_size, learning_rate, momentum, weight_decay)

    def train(self):
        # Not implemented yet
        raise NotImplementedError("TrainCMAES is not yet implemented")


class TrainJADE(Train):
    def __init__(self, model_name, epochs, batch_size, learning_rate, momentum, weight_decay):
        super().__init__(model_name, epochs, batch_size, learning_rate, momentum, weight_decay)

    def train(self):
        print(f"\n Starting JADE...")

        jade = JADE(
            self.model,
            self.trainloader,   # evolve on training data
            self.testloader,    # keep testloader for evaluation
            self.epochs,
            pop_size=15,
            bounds=(-0.5, 0.5),
            c=0.1,
            p=0.05
        )

        best_acc = 0.0
        pbar = tqdm(total=jade.epochs, desc="JADE", unit="gen")

        _ = jade.train()   # returns (None, best_acc_fraction)

        self.history = jade.history

        for gen, acc in enumerate(jade.history, start=1):
            acc_percent = acc * 100.0
            pbar.update(1)
            pbar.set_postfix({'gen_acc': f'{acc_percent:.2f}%', 'best_acc': f'{best_acc:.2f}%'})
            if acc_percent > best_acc:
                best_acc = acc_percent
                print(f"  *** New best model at Generation {gen}: {best_acc:.2f}% ***")

        pbar.close()
        print(f"\n Final Test Accuracy after JADE: {best_acc:.2f}%")
        return best_acc
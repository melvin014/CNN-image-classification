from Checkpoint import Checkpoint, get_method_names, get_model_names, load_existing_checkpoint
from freeze import freeze_all_but_last
import torch
import os

def extract_method_from_filename(filename):
    """Extract method name from checkpoint filename"""
    method_map = {
        'steepestdescent': 'SteepestDescent',
        'adam': 'Adam',
        'differentialevolution': 'DifferentialEvolution',
        'geneticalgorithm': 'GeneticAlgorithm',
        'jade': 'JADE',
    }
    filename_lower = filename.lower()
    for key, value in method_map.items():
        if key in filename_lower:
            return value
    return 'SteepestDescent'

def extract_model_from_filename(filename):
    """Extract model name from checkpoint filename"""
    filename_lower = filename.lower()
    if 'baselinemodel' in filename_lower:
        return 'BaselineModel'
    elif 'resnet20' in filename_lower:
        return 'ResNet20'
    elif 'efficientnet_tiny' in filename_lower:
        return 'EfficientNet_Tiny'
    return 'BaselineModel'

def main():
    print("=== CNN Training System ===")
    
    # Check for existing checkpoints
    checkpoint_file = load_existing_checkpoint()
    
    if checkpoint_file:
        use_checkpoint = input("Do you want to load this checkpoint? (y/n): ").lower().strip()
        if use_checkpoint == 'y':
            model_name = extract_model_from_filename(checkpoint_file)

            # Let user select algorithm to optimize with
            print("\nAvailable Methods:")
            for i, method in enumerate(get_method_names()):
                print(f"{i+1}. {method}")
            method_choice = int(input("Select method to optimize with (number): ")) - 1
            method_name = get_method_names()[method_choice]

            print("Loading checkpoint with default parameters...")
            default_params = {
                'SteepestDescent': dict(epochs=10, batch_size=128, learning_rate=0.1, momentum=0.0, weight_decay=5e-4),
                'Adam': dict(epochs=10, batch_size=128, learning_rate=1e-4, momentum=0.0, weight_decay=5e-4),
                'DifferentialEvolution': dict(epochs=10, batch_size=128, learning_rate=0.1, momentum=0.9, weight_decay=5e-4),
                'GeneticAlgorithm': dict(epochs=10, batch_size=128, learning_rate=0.1, momentum=0.9, weight_decay=5e-4),
                'JADE': dict(epochs=10, batch_size=128, learning_rate=0.1, momentum=0.9, weight_decay=5e-4),
            }
            params = default_params.get(method_name, default_params['SteepestDescent'])
            checkpoint = Checkpoint(method_name=method_name, model_name=model_name, **params)
            checkpoint.load_model(checkpoint_file)
            
            # Print initialization message for loaded checkpoint
            total_params = sum(p.numel() for p in checkpoint.method.model.parameters())
            print(f"\n Initializing {checkpoint.model_name} with {checkpoint.method_name} method")
            print(f" Total parameters: {total_params:,}")
            print(f" Loaded from checkpoint: {checkpoint_file}")
            
            # Offer option to train with last layer unfrozen for evolutionary methods
            if method_name in ['DifferentialEvolution', 'GeneticAlgorithm', 'JADE']:
                unfreeze_option = input("\nUnfreeze last layer for fine-tuning? (y/n): ").lower().strip()
                if unfreeze_option == 'y':
                    print("Training with all layers unfrozen.")
                else:
                    print("Keeping backbone frozen.")
                    freeze_all_but_last(checkpoint.method.model, model_name)
            
            # Continue training or just test
            action = input("Do you want to (t)rain further or (r)un test only? ").lower().strip()
            if action == 't':
                epochs = int(input("Enter number of additional epochs: "))
                checkpoint.method.epochs = epochs
                accuracy = checkpoint.train()
                checkpoint.save_model(test_acc=accuracy)
            else:
                _, accuracy = checkpoint.method.test()
                print(f"Test Accuracy: {accuracy:.2f}%")
            return
    
    # New training setup
    print("\nAvailable Models:")
    for i, model in enumerate(get_model_names()):
        print(f"{i+1}. {model}")
    model_choice = int(input("Select model (number): ")) - 1
    model_name = get_model_names()[model_choice]
    
    print("\nAvailable Methods:")
    for i, method in enumerate(get_method_names()):
        print(f"{i+1}. {method}")
    method_choice = int(input("Select method (number): ")) - 1
    method_name = get_method_names()[method_choice]
    
    # Training parameters
    epochs = int(input("Enter number of epochs: "))
    batch_size = int(input("Enter batch size (128): "))
    learning_rate = float(input("Enter learning rate (0.1): "))
    momentum = float(input("Enter momentum (0.9): "))
    weight_decay = 5e-4
    
    # Create checkpoint and print initialization message
    checkpoint = Checkpoint(method_name, model_name, epochs, batch_size, learning_rate, momentum, weight_decay)
    
    # Apply freezing for evolutionary methods
    if method_name in ['DifferentialEvolution', 'GeneticAlgorithm', 'JADE']:
        freeze_all_but_last(checkpoint.method.model, model_name)
    
    # Count parameters and print initialization message
    total_params = sum(p.numel() for p in checkpoint.method.model.parameters())
    print(f"\n Initializing {model_name} with {method_name} method")
    print(f" Total parameters: {total_params:,}")
    print(f" Training for {epochs} epochs with batch size {batch_size}")
    print(f" Learning rate: {learning_rate}, Momentum: {momentum}, Weight decay: {weight_decay}")
    print("-" * 50)
    
    # Train the model
    accuracy = checkpoint.train()
    
    # Save results
    checkpoint.save_model(test_acc=accuracy)
    print(f"\nTraining completed! Final accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()

# Utilities for freezing CNN backbones and leaving only the last layer trainable.


def freeze_all_but_last(model, model_name):
    """
    Freeze all layers of the CNN except the final classification layer.
    Resets the last layer's parameters.
    """
    # Freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze and reset last layer depending on model type
    if model_name == "BaselineModel":
        for param in model.fc3.parameters():
            param.requires_grad = True
        model.fc3.reset_parameters()

    elif model_name == "ResNet20":
        for param in model.linear.parameters():
            param.requires_grad = True
        model.linear.reset_parameters()

    elif model_name == "EfficientNet_Tiny":
        # Head is typically a small sequential; last element is the classifier
        for param in model.head[-1].parameters():
            param.requires_grad = True
        model.head[-1].reset_parameters()

    else:
        raise ValueError(f"Unknown model name: {model_name}")

    print(f"Last layer unfrozen and randomised for {model_name}")
    return model


def apply_freeze(checkpoint, method_name, model_name):
    """
    Helper used in main/checkpoint flow to freeze the backbone
    when using evolutionary methods.
    """
    if method_name in ["DifferentialEvolution", "GeneticAlgorithm", "JADE"]:
        checkpoint.method.model = freeze_all_but_last(checkpoint.method.model, model_name)



import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineModel(nn.Module):
    def __init__(self, num_classes=10):
        super(BaselineModel, self).__init__()
        
        # First convolutional block
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # 32x32x3 -> 32x32x32
        self.bn1 = nn.BatchNorm2d(32)
        
        # Second convolutional block  
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # 32x32x32 -> 32x32x64
        self.bn2 = nn.BatchNorm2d(64)
        
        # Third convolutional block with downsampling
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # 32x32x64 -> 32x32x128
        self.bn3 = nn.BatchNorm2d(128)
        
        # Fourth convolutional block with downsampling
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1) # 16x16x128 -> 16x16x256
        self.bn4 = nn.BatchNorm2d(256)
        
        # Max pooling layer (used for downsampling)
        self.pool = nn.MaxPool2d(2, 2)  # Halves the spatial dimensions
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
        
        # Fully connected layers
        self.fc1 = nn.Linear(256 * 8 * 8, 512)  # After 2 pooling layers: 32x32 -> 16x16 -> 8x8
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # First block: Conv -> BN -> ReLU -> Pool
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 32x32 -> 16x16
        
        # Second block: Conv -> BN -> ReLU -> Pool  
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 16x16 -> 8x8
        
        # Third block: Conv -> BN -> ReLU (no pooling)
        x = F.relu(self.bn3(self.conv3(x)))  # 8x8 -> 8x8
        
        # Fourth block: Conv -> BN -> ReLU (no pooling)
        x = F.relu(self.bn4(self.conv4(x)))  # 8x8 -> 8x8
        
        # Flatten for fully connected layers
        x = x.view(-1, 256 * 8 * 8)  # Flatten to 1D vector
        
        # Fully connected layers with dropout
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)  # Final output (no activation - CrossEntropyLoss will apply LogSoftmax)
        
        return x

    def __repr__(self):
        return "BaselineCNN"
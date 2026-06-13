import torch
import torch.nn as nn
from torch.utils.data import Subset, DataLoader
from models.vgg import VGG_A_Light_BN
from data.loaders import get_cifar_loader
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device}")

# 获取完整训练集（不设置 n_items）
full_train_loader = get_cifar_loader(train=True, batch_size=64, num_workers=0)
dataset = full_train_loader.dataset
subset = Subset(dataset, list(range(5000)))  # 只取前5000张
train_loader = DataLoader(subset, batch_size=64, shuffle=True, num_workers=0)

learning_rates = [1e-3, 2e-3, 5e-4, 1e-4]
all_losses = []

for lr in learning_rates:
    print(f"Training with LR={lr}")
    model = VGG_A_Light_BN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for epoch in range(3):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if len(losses) >= 500:
                break
        if len(losses) >= 500:
            break
    all_losses.append(losses[:500])
    print(f"  Recorded {len(losses)} steps")

min_len = min(len(l) for l in all_losses)
max_curve = [max(l[i] for l in all_losses) for i in range(min_len)]
min_curve = [min(l[i] for l in all_losses) for i in range(min_len)]

plt.fill_between(range(min_len), min_curve, max_curve, alpha=0.3, color='blue')
plt.plot(min_curve, label='Min loss over LRs')
plt.plot(max_curve, label='Max loss over LRs')
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Loss Landscape (with BN) across different LRs')
plt.legend()
plt.savefig('loss_landscape.png')
print("Saved loss_landscape.png")
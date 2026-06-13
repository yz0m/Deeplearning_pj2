import torch
import torch.nn as nn
from models.vgg import VGG_A_Light_BN   # 刚才添加的类
from data.loaders import get_cifar_loader
import matplotlib.pyplot as plt

device = torch.device("cpu")
print("Using CPU")

train_loader = get_cifar_loader(train=True, batch_size=64, num_workers=0)
val_loader = get_cifar_loader(train=False, batch_size=64, num_workers=0)

model = VGG_A_Light_BN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 10
train_losses = []
val_accs = []

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, pred = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    acc = correct / total
    val_accs.append(acc)
    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, Val Acc: {acc:.4f}")

plt.figure()
plt.plot(train_losses, label='Train Loss (with BN)')
plt.title('Training Loss (With BN)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('loss_with_bn.png')
plt.figure()
plt.plot(val_accs, label='Val Accuracy (with BN)')
plt.title('Validation Accuracy (With BN)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('acc_with_bn.png')
print("Done. Saved loss_with_bn.png and acc_with_bn.png")
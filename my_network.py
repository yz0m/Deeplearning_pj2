import torch
import torch.nn as nn
from data.loaders import get_cifar_loader

# 自定义网络（满足任务1所有要求）
class MyCIFARNet(nn.Module):
    def __init__(self, conv_channels=32, dropout_rate=0.5, activation='relu'):
        super().__init__()
        self.conv1 = nn.Conv2d(3, conv_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(conv_channels)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(conv_channels, conv_channels*2, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(conv_channels*2)
        self.fc1 = nn.Linear(conv_channels*2 * 8 * 8, 256)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(256, 10)
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'leakyrelu':
            self.activation = nn.LeakyReLU(0.1)
        else:
            self.activation = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.activation(self.bn1(self.conv1(x))))
        x = self.pool(self.activation(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = self.activation(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

def train_and_eval(model, optimizer, criterion, train_loader, val_loader, epochs=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    # 评估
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
    return correct / total

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")
    train_loader = get_cifar_loader(train=True, batch_size=128, num_workers=0)
    val_loader = get_cifar_loader(train=False, batch_size=128, num_workers=0)

    # 不同配置列表
    configs = [
        ("Baseline (32ch, Adam, ReLU)", MyCIFARNet(32, 0.5, 'relu'), torch.optim.Adam, 0.001),
        ("More filters (64ch)", MyCIFARNet(64, 0.5, 'relu'), torch.optim.Adam, 0.001),
        ("SGD optimizer", MyCIFARNet(32, 0.5, 'relu'), torch.optim.SGD, 0.01),
        ("LeakyReLU activation", MyCIFARNet(32, 0.5, 'leakyrelu'), torch.optim.Adam, 0.001),
    ]

    results = {}
    for name, model, opt_class, lr in configs:
        print(f"\nTraining {name} ...")
        optimizer = opt_class(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        acc = train_and_eval(model, optimizer, criterion, train_loader, val_loader, epochs=15)
        results[name] = acc
        print(f"{name}: Val Acc = {acc:.4f}")

    # 保存结果
    with open('my_network_results.txt', 'w') as f:
        for name, acc in results.items():
            f.write(f"{name}: {acc:.4f}\n")
    print("\nResults saved to my_network_results.txt")
# vgg_full_conparison.py
import torch
import torch.nn as nn
from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader
import matplotlib.pyplot as plt

# 将所有的训练逻辑都封装到 train_and_record 函数里
def train_and_record(model, name, epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    losses, accs = [], []

    # 使用此处的 dataloader
    train_loader = get_cifar_loader(train=True, batch_size=128, num_workers=2)
    val_loader = get_cifar_loader(train=False, batch_size=128, num_workers=2)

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
        losses.append(avg_loss)

        # 验证准确率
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
        accs.append(acc)
        print(f"{name} Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.4f}")
    return losses, accs

# 程序的主入口，这里就是解决你当前问题的关键！
if __name__ == '__main__':
    import torch.multiprocessing as mp
    mp.freeze_support()  # 在 windows 上安全启动子进程需要这个

    print("Training VGG-A without BN...")
    loss_no, acc_no = train_and_record(VGG_A(), "No BN", epochs=10)
    print("Training VGG-A with BN...")
    loss_bn, acc_bn = train_and_record(VGG_A_BatchNorm(), "With BN", epochs=10)

    # 画图并保存...
    plt.figure()
    plt.plot(loss_no, label='Without BN')
    plt.plot(loss_bn, label='With BN')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('VGG-A Full: Training Loss Comparison')
    plt.legend()
    plt.savefig('vgg_full_loss.png')

    plt.figure()
    plt.plot(acc_no, label='Without BN')
    plt.plot(acc_bn, label='With BN')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('VGG-A Full: Validation Accuracy Comparison')
    plt.legend()
    plt.savefig('vgg_full_acc.png')
    print("Done! Saved vgg_full_loss.png and vgg_full_acc.png")
    
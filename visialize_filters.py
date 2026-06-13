import torch
import matplotlib.pyplot as plt
from models.vgg import VGG_A_Light_BN


model = VGG_A_Light_BN()

# 获取第一个卷积层的权重 (out_channels=16, in_channels=3, kernel_size=3)
weights = model.stage1[0].weight.data.cpu().numpy()  # shape (16, 3, 3, 3)

# 显示前16个滤波器
fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    if i < 16:
        filt = weights[i].transpose(1, 2, 0)  # 变成 (3, 3, 3)
        # 归一化到 [0,1]
        filt = (filt - filt.min()) / (filt.max() - filt.min())
        ax.imshow(filt)
        ax.axis('off')
plt.suptitle('First convolutional layer filters (random init)')
plt.savefig('filters.png')
print("Saved filters.png")
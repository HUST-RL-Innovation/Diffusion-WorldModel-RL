import torch
import torch.nn as nn

# 检查设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用的计算设备: {device}")

# 随便建一个极简的线性层测试一下
dummy_model = nn.Linear(10, 2).to(device)
dummy_input = torch.randn(1, 10).to(device)
output = dummy_model(dummy_input)

print("测试通过！模型输出形状:", output.shape)

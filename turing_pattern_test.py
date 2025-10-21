import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import laplace
import torch
import torch.nn as nn
import torch.optim as optim

# 设置随机种子以复现结果
np.random.seed(42)
torch.manual_seed(42)

# 定义反应-扩散系统的参数
WIDTH, HEIGHT = 128, 128
NUM_STEPS = 5000
DIFFUSION_ACTIVATOR = 0.1
DIFFUSION_INHIBITOR = 0.2
REACT_A = -0.055  # 激活剂自反应系数
REACT_I = -0.062  # 抑制剂自反应系数
ACTIVATE_A = 0.135  # 激活剂对抑制剂的激活强度
INHIBIT_I = 0.072   # 抑制剂对激活剂的抑制强度

# 初始化浓度场
def initialize_fields(width, height):
    u = np.random.rand(height, width) * 0.1 + 0.5  # 激活剂
    v = np.random.rand(height, width) * 0.1 + 0.35  # 抑制剂
    return u.astype(np.float32), v.astype(np.float32)

# 使用PyTorch实现的反应-扩散系统
class TuringSystem(nn.Module):
    def __init__(self):
        super(TuringSystem, self).__init__()
        self.da = nn.Parameter(torch.tensor(DIFFUSION_ACTIVATOR))
        self.di = nn.Parameter(torch.tensor(DIFFUSION_INHIBITOR))
        self.react_a = nn.Parameter(torch.tensor(REACT_A))
        self.react_i = nn.Parameter(torch.tensor(REACT_I))
        self.activate_a = nn.Parameter(torch.tensor(ACTIVATE_A))
        self.inhibit_i = nn.Parameter(torch.tensor(INHIBIT_I))

    def forward(self, u, v, dt=0.5):
        # 计算拉普拉斯算子（扩散项）
        laplacian_u = torch.tensor(laplace(u.detach().cpu().numpy()), dtype=torch.float32).to(u.device)
        laplacian_v = torch.tensor(laplace(v.detach().cpu().numpy()), dtype=torch.float32).to(v.device)

        # 反应项
        reaction_u = self.da * laplacian_u + u - u**3 - v + self.activate_a
        reaction_v = self.di * laplacian_v + u - v * self.inhibit_i + self.react_i

        # 更新浓度场
        u_new = u + reaction_u * dt
        v_new = v + reaction_v * dt

        return u_new, v_new

# 主模拟函数
def simulate_turing():
    # 初始化
    u_np, v_np = initialize_fields(WIDTH, HEIGHT)
    u = torch.tensor(u_np, requires_grad=False)
    v = torch.tensor(v_np, requires_grad=False)

    # 创建模型和优化器
    model = TuringSystem()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("开始模拟图灵斑图...")
    for step in range(NUM_STEPS):
        u, v = model(u, v)
        
        # 每500步可视化一次
        if step % 200 == 0:
            print(f"Step {step}/{NUM_STEPS}")
            plt.figure(figsize=(6, 6))
            plt.imshow(u.detach().cpu().numpy(), cmap='RdYlBu')
            plt.title(f'激活剂浓度场 - Step {step}')
            plt.axis('off')
            plt.show()

    # 最终结果可视化
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(u.detach().cpu().numpy(), cmap='RdYlBu')
    ax[0].set_title('最终激活剂浓度场')
    ax[0].axis('off')
    
    ax[1].imshow(v.detach().cpu().numpy(), cmap='RdYlBu')
    ax[1].set_title('最终抑制剂浓度场')
    ax[1].axis('off')
    
    plt.tight_layout()
    plt.show()

    print("模拟完成！")
    print(f"最终激活剂浓度范围: [{u.min():.3f}, {u.max():.3f}]")
    print(f"最终抑制剂浓度范围: [{v.min():.3f}, {v.max():.3f}]")

if __name__ == "__main__":
    simulate_turing()
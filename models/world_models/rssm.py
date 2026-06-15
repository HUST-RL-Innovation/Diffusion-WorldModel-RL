import torch
import torch.nn as nn


class Encoder(nn.Module):
    """
    1. 视觉/状态编码器 (Encoder)
    作用：把环境中复杂的观测（比如高维度的机器狗关节状态，或者画面）压缩成一个紧凑的“特征向量”。
    """

    def __init__(self, obs_dim, embed_dim):
        super().__init__()
        # 这里先用最简单的多层感知机(MLP)占位
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embed_dim)
        )

    def forward(self, obs):
        return self.net(obs)


class DynamicsModel(nn.Module):
    """
    2. 动力学模型 (Dynamics Model) - 这是世界模型的最核心！
    作用：在机器人的“脑子”里预测未来。给定现在的状态和将要采取的动作，预测下一秒世界会变成什么样。
    """

    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        # 将当前状态和动作拼接起来，预测下一个状态
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )

    def forward(self, state, action):
        # 把状态和动作在特征维度拼接
        x = torch.cat([state, action], dim=-1)
        next_state_pred = self.net(x)
        return next_state_pred


class RewardModel(nn.Module):
    """
    3. 奖励预测器 (Reward Predictor)
    作用：在“梦境”中预测做某个动作能拿多少分。
    """

    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)  # 输出一个具体的奖励标量值
        )

    def forward(self, state):
        return self.net(state)


class WorldModel(nn.Module):
    """
    4. 世界模型大类 (World Model)
    作用：把上面的 Encoder, Dynamics 和 Reward 组装成一个完整的系统。
    """

    def __init__(self, obs_dim, action_dim, state_dim=128):
        super().__init__()
        self.encoder = Encoder(obs_dim=obs_dim, embed_dim=state_dim)
        self.dynamics = DynamicsModel(state_dim=state_dim, action_dim=action_dim, hidden_dim=256)
        self.reward_model = RewardModel(state_dim=state_dim)

    def forward(self, obs, action):
        """
        前向传播：这是一个完整的“脑补”过程
        """
        # 1. 看一眼现实，压缩成内部状态
        current_state = self.encoder(obs)
        # 2. 想象：如果我采取了这个 action，下一秒状态会变成啥？
        next_state = self.dynamics(current_state, action)
        # 3. 评估：这个想象出来的下一秒状态，能给我多少奖励？
        reward = self.reward_model(next_state)

        return next_state, reward


# --- 下面是简单的测试代码 ---
if __name__ == "__main__":
    # 假设环境的观测维度是 11（比如机器人的几个关节角度），动作维度是 3
    model = WorldModel(obs_dim=11, action_dim=3)

    # 假装我们拿到了一个 batch_size=4 的数据
    dummy_obs = torch.randn(4, 11)
    dummy_action = torch.randn(4, 3)

    # 让模型进行一次“脑补”
    next_state_pred, reward_pred = model(dummy_obs, dummy_action)

    print("预测的下一个状态维度:", next_state_pred.shape)
    print("预测的奖励维度:", reward_pred.shape)
    print("恭喜！世界模型的地基搭好了！")
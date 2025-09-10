"""FQL-PPO配置文件示例。

这个文件展示了如何配置和使用FQL-PPO agent。
可以通过 --agent=agents/fql_ppo_config_example.py 来使用这个配置。
"""

import ml_collections
from agents.fql_ppo import get_config as get_base_config


def get_config():
    """获取FQL-PPO的示例配置。
    
    这个配置基于默认配置，并针对特定任务进行了调整。
    """
    # 获取基础配置
    config = get_base_config()
    
    # 可以根据具体任务调整参数
    config.update(dict(
        # 学习率调整
        lr=1e-4,  # 相比默认的3e-4更保守
        
        # PPO参数调整
        clip_epsilon=0.1,  # 更小的clip参数，更稳定的更新
        entropy_coef=0.005,  # 适中的熵正则化
        value_loss_coef=1.0,  # 增加价值函数的重要性
        gae_lambda=0.9,  # GAE参数
        
        # Flow参数调整
        num_coupling_layers=6,  # 更多的coupling layers，更强的表达能力
        flow_loss_coef=0.5,  # 平衡flow loss和其他损失
        temperature=0.8,  # 稍微降低温度，减少探索噪声
        
        # 网络结构调整
        actor_hidden_dims=(256, 256, 256),  # 稍小的网络，防止过拟合
        value_hidden_dims=(256, 256, 256),
        
        # Q-learning参数
        q_agg='min',  # 使用保守的Q值估计
        tau=0.01,  # 更快的目标网络更新
        
        # 训练参数
        batch_size=128,  # 较小的batch size，适合在线学习
    ))
    
    return config


def get_config_for_continuous_control():
    """针对连续控制任务优化的配置。
    
    适用于MuJoCo等连续控制环境。
    """
    config = get_config()
    
    # 连续控制任务的特定调整
    config.update(dict(
        # 更大的网络容量
        actor_hidden_dims=(512, 512, 512, 512),
        value_hidden_dims=(512, 512, 512, 512),
        
        # 更复杂的flow模型
        num_coupling_layers=8,
        
        # 适合连续控制的超参数
        clip_epsilon=0.2,
        entropy_coef=0.01,
        gae_lambda=0.95,
        
        # 更大的batch size用于稳定训练
        batch_size=256,
        lr=3e-4,
    ))
    
    return config


def get_config_for_discrete_control():
    """针对离散控制任务的配置。
    
    虽然FQL-PPO主要设计用于连续动作，但也可以适配离散动作。
    """
    config = get_config()
    
    # 离散控制任务的调整
    config.update(dict(
        # 简化的网络结构
        actor_hidden_dims=(256, 256),
        value_hidden_dims=(256, 256),
        
        # 较少的coupling layers
        num_coupling_layers=4,
        
        # 适合离散动作的超参数
        temperature=1.0,  # 标准温度
        entropy_coef=0.02,  # 更高的熵正则化鼓励探索
        
        # 训练参数
        batch_size=64,
        lr=1e-3,  # 稍高的学习率
    ))
    
    return config

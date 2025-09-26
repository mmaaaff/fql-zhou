"""PPO相关的工具函数。

包含GAE计算、PPO损失计算、熵正则化等PPO算法需要的核心工具函数。
"""

import jax
import jax.numpy as jnp
import optax

from jax import debug

def compute_gae(rewards, values, next_values, dones, gamma=0.99, gae_lambda=0.95):
    """计算Generalized Advantage Estimation (GAE)。
    
    使用GAE方法计算优势函数，能够在偏差和方差之间取得良好平衡。
    
    Args:
        rewards: 奖励序列，形状为 [T, B] 或 [B]
        values: 当前状态的价值函数估计，形状为 [T, B] 或 [B]
        next_values: 下一状态的价值函数估计，形状为 [T, B] 或 [B]
        dones: 终止标志，形状为 [T, B] 或 [B]
        gamma: 折扣因子
        gae_lambda: GAE参数，控制偏差-方差权衡
        
    Returns:
        advantages: 优势函数值，形状与输入相同
        returns: 目标回报值，形状与输入相同
    """
    # TD error: δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
    td_errors = rewards + gamma * next_values * (1 - dones) - values
    
    # GAE: A_t = δ_t + (γλ)(1-done_t) * δ_{t+1} + (γλ)^2(1-done_{t+1}) * δ_{t+2} + ...
    advantages = jnp.zeros_like(rewards)
    advantage = 0.0
    
    # 从后往前计算GAE
    for t in reversed(range(len(rewards))):
        advantage = td_errors[t] + gamma * gae_lambda * (1 - dones[t]) * advantage
        advantages = advantages.at[t].set(advantage)  # jax数组不可变，不能advantages[t] = advantage
    
    # 计算目标回报：returns = advantages + values
    returns = advantages + values
    
    return advantages, returns


def compute_ppo_loss(log_probs, old_log_probs, advantages, clip_epsilon=0.2):
    """计算PPO的clipped surrogate objective。
    
    实现PPO的核心损失函数，使用importance sampling ratio的clip来限制策略更新幅度。
    
    Args:
        log_probs: 当前策略的log概率，形状为 [B] 或 [T, B]
        old_log_probs: 旧策略的log概率，形状与log_probs相同
        advantages: 优势函数值，形状与log_probs相同
        clip_epsilon: PPO clip参数，通常设为0.1-0.3
        
    Returns:
        ppo_loss: PPO损失值（负数，因为我们要最大化目标函数）
        clip_info: 包含clip统计信息的字典
    """
    # 计算importance sampling ratio
    ratio = jnp.exp(log_probs - old_log_probs)
    
    # PPO的两个目标函数
    surr1 = ratio * advantages
    surr2 = jnp.clip(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
    
    # 取较小值作为最终目标
    ppo_objective = jnp.minimum(surr1, surr2)
    ppo_loss = -ppo_objective.mean()  # 负号因为我们要最大化目标
    
    # 统计信息
    clip_info = {
        'ratio_mean': ratio.mean(),
        'ratio_std': ratio.std(),
        'clip_fraction': jnp.mean(jnp.abs(ratio - 1.0) > clip_epsilon),
        'advantages_mean': advantages.mean(),
        'advantages_std': advantages.std(),
    }
    
    return ppo_loss, clip_info

def compute_AWFM_loss(log_probs, old_log_probs, advantages, vel, vel_pred, clip_epsilon=0.2, eps=1e-2):
    """计算Advantage weighted flow matching loss.

    这里输入的log_probs应当为不传递梯度的版本
    仅vel_pred传递梯度
    """

    # 带clipping的版本
    r = jnp.exp(log_probs - old_log_probs)
    sign_A = jnp.sign(advantages)

    # 1. f(r) = g(r) - h(r)
    g_1 = r * sign_A
    g_2 = jnp.clip(r, 1 - clip_epsilon, 1 + clip_epsilon) * sign_A
    g = jnp.minimum(g_1, g_2) * sign_A

    th = 1 + clip_epsilon * sign_A
    ind = jnp.where(r - 1 - clip_epsilon * sign_A > 0, 1.0, 0.0)
    h = th * ((ind - 0.5) * sign_A + 0.5)

    f = g - h

    # 2. coef = A_t / pi_t = r_t * A_t / pi_theta
    # The clipped version: coef = f(r_t) * A_t / pi_theta
    probs_normalized = jnp.exp(log_probs) / jnp.mean(jnp.exp(log_probs))
    coef = f * advantages / (probs_normalized + eps)
    coef = coef / jnp.mean(jnp.abs(coef))

    # 不带clipping的版本
    # r = jnp.exp(log_probs - old_log_probs)
    # old_probs_normalized = jnp.exp(old_log_probs) / jnp.mean(jnp.exp(old_log_probs))
    # coef = advantages / (old_probs_normalized + eps)
    # coef = coef / jnp.sum(jnp.abs(coef))



    # 简化版
    # r = jnp.exp(log_probs - old_log_probs)
    # r_clipped = jnp.minimum(r, 1 + clip_epsilon)
    # coef = r_clipped * jnp.where(advantages > 0, advantages, 0)
    # coef = coef / jnp.mean(jnp.abs(coef))


    # debug.print('f = {}', f)  # xxx
    # debug.print('advantages = {}', advantages)  # xxx
    # debug.print('probs_normalized = {}', probs_normalized)  # xxx
    # debug.print('coef = {}', coef)  # xxx

    # 3. Flow matching loss
    fm_losses = jnp.mean((vel_pred - vel) ** 2, axis=1)
    awfm_loss = jnp.mean(coef * fm_losses)

    info = {
        'ratio_mean': r.mean(),
        'ratio_std': r.std(),
        'clip_fraction': jnp.mean(jnp.abs(r - 1.0) > clip_epsilon),
        'advantages_mean': advantages.mean(),
        'advantages_abs_mean': jnp.mean(jnp.abs(advantages)),
        'coef_abs_mean': jnp.mean(jnp.abs(coef)),
        'coef_max': jnp.max(coef),
        'coef_min': jnp.min(coef),
        'advantages_std': advantages.std(),
    }
    
    return awfm_loss, info




def compute_entropy_loss(log_probs, old_log_probs):
    ratio = jnp.exp(log_probs - old_log_probs)
    entropy_loss = jnp.mean(log_probs * ratio)
    return entropy_loss


def compute_value_loss(predicted_values, target_returns, value_loss_coef=0.5):
    """计算价值函数损失。
    
    使用均方误差损失训练价值网络，用于估计状态价值函数。
    
    Args:
        predicted_values: 预测的状态价值，形状为 [B] 或 [T, B]
        target_returns: 目标回报值，形状与predicted_values相同
        value_loss_coef: 价值损失系数
        
    Returns:
        value_loss: 价值函数损失
        value_info: 价值函数统计信息
    """
    value_loss = value_loss_coef * jnp.mean(jnp.square(predicted_values - target_returns))
    
    value_info = {
        'value_mean': predicted_values.mean(),
        'value_std': predicted_values.std(),
        'returns_mean': target_returns.mean(),
        'returns_std': target_returns.std(),
        'value_loss': value_loss,
    }
    
    return value_loss, value_info


def normalize_advantages(advantages, epsilon=1e-8):
    """标准化优势函数。
    
    将优势函数标准化为零均值、单位方差，有助于训练稳定性。
    
    Args:
        advantages: 优势函数值
        epsilon: 防止除零的小常数
        
    Returns:
        normalized_advantages: 标准化后的优势函数
    """
    return (advantages - advantages.mean()) / (advantages.std() + epsilon)


def compute_explained_variance(y_pred, y_true):
    """计算解释方差，用于评估价值函数的拟合质量。
    
    Args:
        y_pred: 预测值
        y_true: 真实值
        
    Returns:
        explained_var: 解释方差，范围在(-∞, 1]，1表示完美拟合
    """
    var_y = jnp.var(y_true)
    return 1 - jnp.var(y_true - y_pred) / (var_y + 1e-8)


class ManualLRWrapper:
    def __init__(self, opt_fn, lr=1e-3, b1=0.9, b2=0.999):
        """
        优化器的 wrapper, 可在训练过程中动态修改学习率和 Adam 的 beta 参数
        opt_fn: 一个返回 optax 优化器的函数，比如 optax.adam、optax.sgd
        """
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        # 将要动态调整的超参数都写出来
        self.opt = optax.inject_hyperparams(opt_fn)(
            learning_rate=self.lr,
            b1=self.b1,
            b2=self.b2
        )

    def init(self, params):
        return self.opt.init(params)

    def update(self, grads, opt_state, params):
        # 每次 update 时用当前的属性覆盖
        return self.opt.update(
            grads, opt_state, params,
            hyperparams={
                "learning_rate": self.lr,
                "b1": self.b1,
                "b2": self.b2
            }
        )



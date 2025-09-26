"""Advantage weighted flow matching (FQL-AWFM) agent implementation.

结合了Flow Q-learning的连续动作建模和AWFM的策略优化机制。
使用normalizing flow建模策略分布，支持精确的log-probability计算。
"""

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField_revertible, Value
from utils.ppo_utils import (
    compute_gae, 
    compute_AWFM_loss, 
    compute_entropy_loss,
    compute_value_loss,
    normalize_advantages,
    ManualLRWrapper
)

class FQLAWFMAgent(flax.struct.PyTreeNode):
    """Flow Q-learning with AWFM (FQL-AWFM) agent.
    
    结合了Flow Q-learning的连续动作建模和AWFM的策略优化。
    使用affine coupling layers实现的normalizing flow来建模策略分布，
    支持精确的log-probability计算用于AWFM更新。
    
    主要特点：
    1. 使用基于affine coupling layers的flow matching建模连续动作策略
    2. 结合Q-learning进行价值估计
    3. 使用AWFM进行策略优化
    4. 支持GAE优势函数估计
    
    Attributes:
        rng: JAX随机数生成器
        network: 包含所有网络模块的ModuleDict
        config: 配置参数字典
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def merge_actions(actions):
        merged_actions = (actions[..., :actions.shape[-1] // 2] + actions[..., actions.shape[-1] // 2:]) / 2.0
        return jnp.clip(merged_actions, -1, 1)

    @staticmethod
    def double_actions(actions):
        return jnp.concatenate([actions, actions], axis=-1)

    def critic_loss(self, batch, grad_params, rng):  # offline / online
        """计算Q-network的TD损失。"""
        rng, sample_rng = jax.random.split(rng)
        
        # 使用当前策略采样下一状态的动作
        next_actions = self.network.select('flow_policy')(
            batch['next_observations'],
            params=None,  # Stop the gradients
            sample_actions=True,
            seed=sample_rng,
            merge=True
        )
        next_actions = jnp.clip(next_actions, -1, 1)

        # 计算目标Q值
        next_qs = self.network.select('target_critic')(
            batch['next_observations'], actions=next_actions
        )  # 这里也stop gradients
        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(axis=0)
        else:
            next_q = next_qs.mean(axis=0)

        # TD目标
        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q
        
        # 当前Q值
        q = self.network.select('critic')(
            batch['observations'], actions=self.merge_actions(batch['actions']), params=grad_params
        )
        
        # TD误差
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'target_q_mean': target_q.mean(),
        }

    def value_loss(self, batch, grad_params):  # online (离线情况下batch中没有returns字段)
        """计算价值网络损失（用于AWFM的baseline）。
        
        训练状态价值函数V(s)，用于计算优势函数和作为PPO的baseline。"""
        # 预测状态价值
        predicted_values = self.network.select('value')(
            batch['observations'], params=grad_params
        )#.squeeze(-1)
        
        # 计算价值损失
        value_loss, value_info = compute_value_loss(
            predicted_values, 
            batch['returns'],  # 在main_fql_ppo中会计算
            self.config['value_loss_coef']
        )
        
        return value_loss, value_info

    def actor_loss(self, batch, grad_params, entropy_coef=0.005, rng=None):  # online
        """计算AWFM策略损失，包括clip objective和熵正则化。
        
        实现AWFM的核心损失函数"""
        # 计算当前策略的log概率
        current_log_probs = self.network.select('flow_policy')(
            batch['observations'],
            params=grad_params,
            compute_logprobs=True,
            compound_actions=batch['actions']
        )

        current_log_probs_nograd = jax.lax.stop_gradient(current_log_probs)

        # 随机产生 x_0 和 t, 并计算 vel 和 vel_pred
        batch_size, action_dim = batch['actions'].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim // 2))
        x_1 = self.merge_actions(batch['actions'])
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        # 计算 vel_pred
        vel_pred = self.network.select('flow_policy')(
            batch['observations'],
            x_t,
            t,
            params=grad_params
        )

        # AWFM loss
        awfm_loss, awfm_info = compute_AWFM_loss(current_log_probs_nograd, batch['old_log_probs'], batch['advantages'], vel, vel_pred, self.config['clip_epsilon'])

        # Entropy loss
        entropy_loss = compute_entropy_loss(current_log_probs, batch['old_log_probs'])

        total_loss = self.config['awfm_coef'] * awfm_loss + entropy_coef * entropy_loss
        # total_loss = 0*total_loss
        
        # 合并统计信息
        info = {
            'awfm_loss': awfm_loss,
            'entropy_loss': entropy_loss,
            **awfm_info
        }
        
        return total_loss, info

    def compression_loss(self, batch, grad_params, rng):  # online
        """计算压缩损失，用于维持双action的接近性。"""
        compound_actions, _ = self.network.select('flow_policy')(
            batch['observations'],
            params=grad_params,
            sample_actions=True,
            seed=rng,
            merge=False
        )
        action_x = compound_actions[..., :compound_actions.shape[-1] // 2]
        action_y = compound_actions[..., compound_actions.shape[-1] // 2:]
        compression_loss = jnp.mean((action_x - action_y) ** 2)
        info = {
            'compression_loss': compression_loss,
        }
        return compression_loss, info

    def flow_loss(self, batch, grad_params, rng, Q_coef=1.0):  # offline
        """计算flow matching损失，用于训练normalizing flow。
        
        使用flow matching目标训练normalizing flow，确保flow能够准确建模动作分布。"""
        batch_size, action_dim = batch['actions'].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        # Flow matching: 从噪声到真实动作的直线路径
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim // 2))
        x_1 = self.merge_actions(batch['actions'])
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        # 预测速度场
        pred_vel = self.network.select('flow_policy')(
            batch['observations'],
            x_t,
            t,
            params=grad_params
        )
        
        # Flow matching loss
        flow_loss = jnp.mean((pred_vel - vel) ** 2)

        # Q loss
        actor_actions = self.network.select('flow_policy')(
            batch['observations'],
            params=grad_params,
            sample_actions=True,
            seed=rng,
            merge=True
        )
        actor_actions = jnp.clip(actor_actions, -1, 1)
        qs = self.network.select('critic')(batch['observations'], actions=actor_actions)
        q = jnp.mean(qs, axis=0)
        q_loss = -q.mean()
        if self.config['normalize_q_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
            q_loss = lam * q_loss

        # Total loss
        total_loss = self.config['alpha'] * flow_loss + Q_coef * q_loss

        # Additional metrics for logging.
        mse = jnp.mean((actor_actions - self.merge_actions(batch['actions'])) ** 2)

        return total_loss, {
            'flow_loss': flow_loss,
            'q_loss': q_loss,
            'q': q.mean(),
            'mse': mse,
            'velocity_norm': jnp.mean(jnp.linalg.norm(vel, axis=-1)),
        }


    @jax.jit
    def total_loss_offline(self, batch, grad_params, rng=None):
        """计算offline总损失。
        
        组合所有损失项：Q损失和flow损失。
        
        Args:
            batch: 训练批次数据
            grad_params: 梯度参数
            rng: 随机数生成器
            
        Returns:
            total_loss: 总损失值
            info: 包含各项损失统计的字典
        """
        info = {}
        rng = rng if rng is not None else self.rng
        rng, critic_rng, flow_rng, compression_rng = jax.random.split(rng, 4)
        
        # Q-learning损失
        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        # Flow matching损失
        flow_loss, flow_info = self.flow_loss(batch, grad_params, flow_rng, Q_coef=1.0)
        for k, v in flow_info.items():
            info[f'flow/{k}'] = v

        # Compression损失
        compression_loss, compression_info = self.compression_loss(batch, grad_params, compression_rng)
        for k, v in compression_info.items():
            info[f'compression/{k}'] = v

        # 组合总损失
        total_loss = critic_loss + flow_loss + self.config['compress_coef'] * compression_loss
        info['total_loss'] = total_loss
        return total_loss, info


    @jax.jit
    def total_loss_value(self, batch, grad_params):
        """计算value网络损失。"""
        info = {}
        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v
        return value_loss, info

    @jax.jit
    def total_loss_online(self, batch, grad_params, rng=None):
        """计算online总损失。
        
        组合所有损失项：Q损失、价值损失和PPO损失。
        """
        info = {}
        rng = rng if rng is not None else self.rng
        rng, critic_rng, actor_rng, compression_rng = jax.random.split(rng, 4)

        # 价值函数损失
        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        # Actor策略损失
        actor_loss, actor_info = self.actor_loss(batch, grad_params, self.config['entropy_coef'], actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        # Compression损失
        compression_loss, compression_info = self.compression_loss(batch, grad_params, compression_rng)
        for k, v in compression_info.items():
            info[f'compression/{k}'] = v

        total_loss = value_loss + actor_loss + self.config['compress_coef'] * compression_loss
        info['total_loss'] = total_loss
        return total_loss, info


    def target_update(self, network, module_name):
        """更新目标网络。
        
        使用软更新方式更新目标网络参数。
        
        Args:
            network: 网络对象
            module_name: 模块名称
        """
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update_offline(self, batch):
        """offline更新agent并返回新的agent和信息字典。
        
        执行一步梯度更新，包括所有网络的参数更新和目标网络的软更新。
        注意：batch应该已经包含预计算的advantages和returns。
        
        Args:
            batch: 训练批次数据，应包含advantages和returns字段
            
        Returns:
            new_agent: 更新后的agent实例
            info: 包含训练统计信息的字典
        """
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss_offline(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn, grad_normalize=self.config['grad_norm'])
        
        # 更新目标网络
        self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update_online(self, batch):
        """online更新agent并返回新的agent和信息字典。
        
        执行一步梯度更新，包括所有网络的参数更新和目标网络的软更新。
        注意：batch应该已经包含预计算的advantages和returns。
        
        Args:
            batch: 训练批次数据，应包含advantages和returns字段
            
        Returns:
            new_agent: 更新后的agent实例
            info: 包含训练统计信息的字典
        """
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss_online(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn, grad_normalize=self.config['grad_norm'])

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update_value(self, batch):
        """仅更新Value network"""
        def loss_fn(grad_params):
            return self.total_loss_value(batch, grad_params)
        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn, grad_normalize=self.config['grad_norm'])
        return self.replace(network=new_network), info

    # Sample actions with logprobs
    @jax.jit
    def sample_actions_with_logprobs(self, observations, seed, temperature=1.0):
        """从flow策略中采样动作并计算log概率。
        
        Args:
            observations: 观测值，形状为 [B, obs_dim]
            seed: 随机种子
            merge: 是否合并动作
            temperature: 温度参数，控制探索程度
            
        Returns:
            actions: 采样的动作，形状为 [B, action_dim]
            log_probs: 对应的log概率，形状为 [B]
        """
        actions, log_probs = self.network.select('flow_policy')(
            observations, 
            sample_actions=True,
            seed=seed, merge=False
        )
        return actions, log_probs

    @jax.jit
    def sample_actions(self, observations, seed=None, merge=True, temperature=1.0):
        """采样动作（兼容现有接口）。
        
        为了与现有代码兼容，提供标准的sample_actions接口。
        
        Args:
            observations: 观测值
            seed: 随机种子
            merge: 是否合并动作
            temperature: 温度参数
            
        Returns:
            actions: 采样的动作
        """
        actions = self.network.select('flow_policy')(
            observations, 
            sample_actions=True,
            seed=seed, merge=merge
        )
        if merge:
            actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def compute_log_probs(self, observations, actions):
        return self.network.select('flow_policy')(
            observations,
            compute_logprobs=True,
            compound_actions=actions
        )

    @jax.jit
    def value_infer(self, observations):
        return self.network.select('value')(observations)


    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """创建FQL-PPO agent实例。

        Args:
            seed: 随机种子
            ex_observations: 示例观测数据，用于网络初始化
            ex_actions: 示例动作数据，用于网络初始化  
            config: 配置参数字典

        Returns:
            创建的FQL-PPO agent实例
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]
        ex_times = ex_actions[..., :1]  # 创建示例时间维度

        # 定义编码器
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['value'] = encoder_module()
            encoders['flow_policy'] = encoder_module()

        # 定义网络
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        
        value_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=1,
            encoder=encoders.get('value'),
        )
        
        flow_policy_def = ActorVectorField_revertible(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('flow_policy'),
            flow_steps=config['flow_steps'],
            p_mix=config['p_mix'],
        )

        # 网络信息字典
        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            value=(value_def, (ex_observations,)),
            flow_policy=(flow_policy_def, (ex_observations, ex_actions, ex_times)),
        )
        
        # 分离网络定义和参数
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        # if config['adaptive_lr']:
        #     network_tx = ManualLRWrapper(optax.adam, lr=config['lr'])
        # else:
        #     network_tx = optax.adam(learning_rate=config['lr_value'])
        network_tx = optax.adam(learning_rate=config['lr_offline'])  # note
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        # 初始化目标网络
        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        # 设置配置参数
        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    """获取FQL-PPO的默认配置。
    
    Returns:
        包含所有超参数的配置字典
    """
    config = ml_collections.ConfigDict(
        dict(
            agent_name='fql_awfm',  # Agent名称
            
            # 观测和动作维度（自动设置）
            ob_dims=ml_collections.config_dict.placeholder(list),
            action_dim=ml_collections.config_dict.placeholder(int),
            
            # 网络结构参数
            actor_hidden_dims=(512, 512, 512, 512),  # Flow策略网络隐藏层维度
            value_hidden_dims=(512, 512, 512, 512),  # 价值网络隐藏层维度
            layer_norm=True,  # 是否使用layer normalization
            actor_layer_norm=False,  # Actor是否使用layer normalization
            p_mix=0.93,  # Flow混合程度
            compress_coef=0.01,  # 维持双action的接近性 # xxx
            
            # 训练参数  
            lr_offline=3e-5,  # offline学习率  # xxx
            lr=1e-20,  # 学习率  # xxx
            lr_value=3e-4,  # 价值网络学习率  # xxx
            batch_size=256,  # 批次大小
            grad_norm=None,  # 梯度范数  # xxx
            
            # AWFM参数
            clip_epsilon=0.2,  # PPO clip参数
            value_loss_coef=0.01,  # 价值损失系数  # xxx
            gae_lambda=0.95,  # GAE参数
            entropy_coef=0.0005,  # 熵正则化系数
            desired_KL=0.01,  # 期望KL值  # xxx
            adaptive_lr=True,  # AWFM时是否依据KL散度自适应调整学习率  # xxx
            awfm_coef=1.0,  # AWFM损失系数  # xxx
            
            # Q-learning参数
            discount=0.99,  # 折扣因子
            tau=0.005,  # 目标网络更新率
            q_agg='mean',  # Q值聚合方式 ('mean' 或 'min')
            normalize_q_loss=False,  # 是否归一化Q损失
            
            # Flow参数
            alpha=10.0,  # Flow损失系数
            flow_steps=20,  # Flow积分步数
            temperature=1.0,  # 采样温度
            
            # 编码器参数
            encoder=ml_collections.config_dict.placeholder(str),  # 视觉编码器名称
        )
    )
    return config

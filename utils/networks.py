from typing import Any, Optional, Sequence

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0, 'intermediates': 0},  # 参数和中间变量堆叠方式，0即按0轴堆叠，即全独立；None则为全共享。
        split_rngs={'params': True},  # 是否采用不同随机种子进行初始化
        in_axes=in_axes,  # 0即分割输入给不同成员；None即共享同一输入
        out_axes=out_axes,  # 输出是否堆叠，0则堆叠
        axis_size=num_qs,  # 要创建多少网络副本（多少成员）
        **kwargs,
    )  # 最终输出 (num_qs, batch_size, output_dim)


class Identity(nn.Module):
    """Identity layer."""

    def __call__(self, x):
        return x


class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
    """

    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
            if i == len(self.hidden_dims) - 2:
                self.sow('intermediates', 'feature', x)
        return x


class LogParam(nn.Module):
    """Scalar parameter module with log scale."""

    init_value: float = 1.0

    @nn.compact
    def __call__(self):
        log_value = self.param('log_value', init_fn=lambda key: jnp.full((), jnp.log(self.init_value)))
        return jnp.exp(log_value)


class TransformedWithMode(distrax.Transformed):
    """Transformed distribution with mode calculation."""

    def mode(self):
        return self.bijector.forward(self.distribution.mode())


class Actor(nn.Module):
    """Gaussian actor network.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        log_std_min: Minimum value of log standard deviation.
        log_std_max: Maximum value of log standard deviation.
        tanh_squash: Whether to squash the action with tanh.
        state_dependent_std: Whether to use state-dependent standard deviation.
        const_std: Whether to use constant standard deviation.
        final_fc_init_scale: Initial scale of the final fully-connected layer.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    log_std_min: Optional[float] = -5
    log_std_max: Optional[float] = 2
    tanh_squash: bool = False
    state_dependent_std: bool = False
    const_std: bool = True
    final_fc_init_scale: float = 1e-2
    encoder: nn.Module = None

    def setup(self):
        self.actor_net = MLP(self.hidden_dims, activate_final=True, layer_norm=self.layer_norm)
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        if self.state_dependent_std:
            self.log_std_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        else:
            if not self.const_std:
                self.log_stds = self.param('log_stds', nn.initializers.zeros, (self.action_dim,))

    def __call__(
        self,
        observations,
        temperature=1.0,
    ):
        """Return action distributions.

        Args:
            observations: Observations.
            temperature: Scaling factor for the standard deviation.
        """
        if self.encoder is not None:
            inputs = self.encoder(observations)
        else:
            inputs = observations
        outputs = self.actor_net(inputs)

        means = self.mean_net(outputs)
        if self.state_dependent_std:
            log_stds = self.log_std_net(outputs)
        else:
            if self.const_std:
                log_stds = jnp.zeros_like(means)
            else:
                log_stds = self.log_stds

        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)

        distribution = distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)
        if self.tanh_squash:
            distribution = TransformedWithMode(distribution, distrax.Block(distrax.Tanh(), ndims=1))

        return distribution


class Value(nn.Module):
    """Value/critic network.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True
    num_ensembles: int = 2
    encoder: nn.Module = None

    def setup(self):
        mlp_class = MLP
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        value_net = mlp_class((*self.hidden_dims, 1), activate_final=False, layer_norm=self.layer_norm)

        self.value_net = value_net

    def __call__(self, observations, actions=None):
        """Return values or critic values.

        Args:
            observations: Observations.
            actions: Actions (optional).
        """
        if self.encoder is not None:
            inputs = [self.encoder(observations)]
        else:
            inputs = [observations]
        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs).squeeze(-1)

        return v


class ActorVectorField(nn.Module):
    """Actor vector field network for flow matching.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    encoder: nn.Module = None

    def setup(self) -> None:
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)

    @nn.compact
    def __call__(self, observations, actions, times=None, is_encoded=False):
        """Return the vectors at the given states, actions, and times (optional).

        Args:
            observations: Observations. [b, 42]
            actions: Actions.           [b, 8]
            times: Times (optional).
            is_encoded: Whether the observations are already encoded.
        """
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)
        if times is None:
            inputs = jnp.concatenate([observations, actions], axis=-1)
        else:
            inputs = jnp.concatenate([observations, actions, times], axis=-1)

        v = self.mlp(inputs)

        return v


class ActorVectorField_revertible(nn.Module):
    """Flow策略网络，基于ActorVectorField但使用affine coupling layers。
    使用affine coupling layers结构来预测速度场并支持精确的log概率计算。
    
    Attributes:
        hidden_dims: 隐藏层维度序列
        action_dim: 动作维度
        layer_norm: 是否使用layer normalization
        encoder: 可选的编码器模块
        flow_steps: 可选的采样动作时的flow时间步数量
        p_mix: affine coupling layers的混合程度
    """
    
    hidden_dims: Sequence[int]
    action_dim: int    
    layer_norm: bool = False
    encoder: nn.Module = None
    flow_steps: int = 10
    p_mix: float = 0.93  # 添加缺失的p_mix属性定义
    
    def setup(self):
        """初始化网络组件。"""        
        # MLP，用作vector field预测
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)
    
    
    def __call__(self, observations, actions=None, times=None, is_encoded=False, 
                sample_actions=False, flow_steps=None, seed=None, merge=False, 
                compute_logprobs=False, compound_actions=None):
        """前向传播，主要功能是预测速度场。
        
        Args:
            observations: 观测输入，形状为 [B, obs_dim]
            actions: 动作输入，形状为 [B, action_dim]
            times: 时间输入，形状为 [B, 1]
            is_encoded: 观测是否已经编码
            
        Returns:
            velocity: 速度场预测 [B, action_dim]
        """
        # 编码观测
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)

        if sample_actions:
            return self.sample_actions(observations, flow_steps, is_encoded=True, seed=seed, merge=merge)
        elif compute_logprobs:
            return self.compute_logprobs(observations, compound_actions, is_encoded=True)
        else:
            inputs = jnp.concatenate([observations, actions, times], axis=-1)
            # 通过MLP预测速度场
            velocity = self.mlp(inputs)
            return velocity
    
    def sample_actions(self, observations, flow_steps=None, is_encoded=False, seed=None, merge=False):
        """采样动作并计算log概率。注意这里输出的是一个复合动作compound action。
        
        Args:
            observations: 观测输入
            flow_steps: flow步数，如果为None则使用默认值
            is_encoded: 观测是否已经编码
            seed: 随机种子
            merge: 是否合并动作
            
        Returns:
            compound_actions: 复合动作 [actions, actions_dummy]
            logprobs: log概率
        """
        if flow_steps is None:
            flow_steps = self.flow_steps
        if seed is None:
            seed = jax.random.PRNGKey(0)

        noises = jax.random.normal(seed, (*observations.shape[:-1], self.action_dim))
        compound_actions, log_det_jacobian = self._forward(observations, noises, flow_steps, is_encoded)

        # 计算log概率：标准正态分布的log概率 + 雅可比行列式的对数
        log_prob_noise = -0.5 * jnp.sum(noises ** 2, axis=-1) - 0.5 * self.action_dim * jnp.log(2 * jnp.pi)
        # 使用变量变换公式：log p(a) = log p(z) - log |det J|, J = da/dz
        logprobs = log_prob_noise - log_det_jacobian.squeeze(-1)

        if merge:
            actions = (compound_actions[..., :self.action_dim] + compound_actions[..., self.action_dim:]) / 2.0
            return actions
        else:
            return compound_actions, logprobs

    # def sample_actions(self, observations, flow_steps=None, is_encoded=False, seed=None, merge=False):
    #     """使用Euler方法采样动作。"""
    #     if flow_steps is None:
    #         flow_steps = self.flow_steps
    #     if seed is None:
    #         seed = jax.random.PRNGKey(0)
    #     if not is_encoded and self.encoder is not None:
    #         observations = self.encoder(observations)

    #     action_seed, noise_seed = jax.random.split(seed)
    #     noises = jax.random.normal(noise_seed, (*observations.shape[:-1], self.action_dim))
    #     actions = noises
    #     for i in range(flow_steps):
    #         t = jnp.full((*observations.shape[:-1], 1), i / flow_steps)
    #         vels = self.mlp(jnp.concatenate([observations, actions, t], axis=-1))
    #         actions = actions + vels / flow_steps
    #     actions = jnp.clip(actions, -1, 1)
    #     return actions


    def compute_logprobs(self, observations, compound_actions, is_encoded=False):
        """计算给定动作的log概率。
        
        Args:
            observations: 观测输入
            compound_actions: 复合动作
            is_encoded: 观测是否已经编码
            
        Returns:
            logprobs: log概率
        """        
        # 通过反向变换得到噪声和雅可比行列式
        noises, log_det_jacobian = self._inverse(observations, compound_actions, is_encoded)
        
        # 计算标准正态分布的log概率
        log_prob_noise = -0.5 * jnp.sum(noises ** 2, axis=-1) - 0.5 * self.action_dim * jnp.log(2 * jnp.pi)
        
        # 使用变量变换公式：log p(a) = log p(z) + log |det J|, J = dz/da
        logprobs = log_prob_noise + log_det_jacobian.squeeze(-1)
        
        return logprobs

    def _forward(self, observations, noises, flow_steps, is_encoded=False):
        """使用affine coupling layers正向求解flow。
        
        Args:
            observations: 观测
            noises: 初始噪声
            flow_steps: flow步数
            is_encoded: 观测是否已经编码
            
        Returns:
            compound_actions: 复合动作 [actions, actions_dummy]
            log_det_jacobians: 雅可比行列式的对数
        """
        # 编码观测
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)
            
        actions = noises
        actions_dummy = jnp.copy(actions)
        
        # 使用affine coupling layers求解flow，同时计算Jacobian行列式
        log_det_jacobians = jnp.zeros((*observations.shape[:-1], 1))
        
        for i in range(flow_steps):
            t = jnp.full((*observations.shape[:-1], 1), i / flow_steps)
            
            # 计算速度场
            vels = self.mlp(jnp.concatenate([observations, actions_dummy, t], axis=-1))
            actions = actions + vels / flow_steps
            
            vels_dummy = self.mlp(jnp.concatenate([observations, actions, t], axis=-1))
            actions_dummy = actions_dummy + vels_dummy / flow_steps

            # Affine coupling混合
            actions = actions * self.p_mix + actions_dummy * (1 - self.p_mix)
            actions_dummy = actions_dummy * self.p_mix + actions * (1 - self.p_mix)
            
            # 更新雅可比行列式
            log_det_jacobians = log_det_jacobians + jnp.log(self.p_mix) + jnp.log(self.p_mix)
        
        # 使用tanh映射到有效范围
        # actions_tanh = jnp.tanh(actions)
        # actions_dummy_tanh = jnp.tanh(actions_dummy)
        
        # # tanh变换的雅可比行列式
        # log_det_tanh = jnp.sum(jnp.log(1 - actions_tanh ** 2), axis=-1, keepdims=True) + \
        #                jnp.sum(jnp.log(1 - actions_dummy_tanh ** 2), axis=-1, keepdims=True)
        # log_det_jacobians = log_det_jacobians + log_det_tanh

        # compound_actions = jnp.concatenate([actions_tanh, actions_dummy_tanh], axis=-1)

        compound_actions = jnp.concatenate([actions, actions_dummy], axis=-1)

        return compound_actions, log_det_jacobians
    
    def _inverse(self, observations, compound_actions, is_encoded=False):
        """通过coupling layers进行反向变换。
        
        Args:
            compound_actions: 复合动作 [actions, actions_dummy]
            observations: 观测
            is_encoded: 观测是否已经编码
        Returns:
            latent: 反变换得到的噪声 (actions和actions_dummy的平均)
            log_det_jacobian: 雅可比行列式的对数
        """
        # # 分离复合动作
        # action_dim = compound_actions.shape[-1] // 2
        # actions_tanh = compound_actions[..., :action_dim]
        # actions_dummy_tanh = compound_actions[..., action_dim:]
        
        # # 反向tanh变换
        # actions = jnp.arctanh(jnp.clip(actions_tanh, -0.99, 0.99))
        # actions_dummy = jnp.arctanh(jnp.clip(actions_dummy_tanh, -0.99, 0.99))


        # # tanh反变换的雅可比行列式
        # log_det_jacobians = -jnp.sum(jnp.log(1 - actions_tanh ** 2), axis=-1, keepdims=True) - \
        #                    jnp.sum(jnp.log(1 - actions_dummy_tanh ** 2), axis=-1, keepdims=True)

        # 分离复合动作
        action_dim = compound_actions.shape[-1] // 2
        actions = compound_actions[..., :action_dim]
        actions_dummy = compound_actions[..., action_dim:]
        
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)

        log_det_jacobians = jnp.zeros((*observations.shape[:-1], 1))
        
        # 反向affine coupling layers
        for i in reversed(range(self.flow_steps)):
            # 反向混合操作
            actions_dummy = (actions_dummy - actions * (1 - self.p_mix)) / self.p_mix
            actions = (actions - actions_dummy * (1 - self.p_mix)) / self.p_mix
            log_det_jacobians = log_det_jacobians - jnp.log(self.p_mix) - jnp.log(self.p_mix)
            
            # 反向flow步骤
            t = jnp.full((*observations.shape[:-1], 1), i / self.flow_steps)

            vels_dummy = self.mlp(jnp.concatenate([observations, actions, t], axis=-1))
            actions_dummy = actions_dummy - vels_dummy / self.flow_steps
            
            vels = self.mlp(jnp.concatenate([observations, actions_dummy, t], axis=-1))
            actions = actions - vels / self.flow_steps
        
        # 计算平均作为latent
        latent = (actions + actions_dummy) / 2.0
        
        return latent, log_det_jacobians

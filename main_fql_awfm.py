import os
import platform

import json
import random
import time

import jax
import jax.numpy as jnp
import optax
from flax.traverse_util import flatten_dict, unflatten_dict
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb
from utils.ppo_utils import ManualLRWrapper

import time

FLAGS = flags.FLAGS

# 运行/存储
flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')
flags.DEFINE_string('restore_remark', None, 'Restore remark.')
# 训练步数/频率
flags.DEFINE_integer('offline_steps', 1000000, 'Total number of offline steps.')
flags.DEFINE_integer('value_steps', 200000, 'Number of steps for value network training before online training starts.')
flags.DEFINE_integer('online_steps', 1000000, 'Total number of training steps.')
flags.DEFINE_integer('rollout_length', 2048, 'Length of each rollout for PPO.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('log_interval_offline', 5000, 'Logging interval for offline training.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('eval_interval_offline', 100000, 'Evaluation interval for offline training.')
flags.DEFINE_integer('save_interval', 100000, 'Saving interval.')
flags.DEFINE_integer('save_interval_offline', 100000, 'Saving interval for offline training.')
flags.DEFINE_integer('ppo_epochs', 4, 'Number of PPO epochs per rollout.')
flags.DEFINE_integer('minibatch_size', 256, 'Minibatch size for PPO updates.')
flags.DEFINE_string('project', 'fql', 'Project name.')
# 评估与视频
flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
# 数据处理
flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')

config_flags.DEFINE_config_file('agent', 'agents/fql_awfm.py', lock_config=False)


def collect_rollout(agent, env, rollout_length, rng, frame_stack=None, p_aug=None):
    """收集一个完整的rollout用于AWFM训练。
    
    Args:
        agent: FQL-AWFM agent
        env: 环境
        rollout_length: rollout长度
        rng: 随机数生成器
        frame_stack: 帧堆叠数量（如果为None则不进行帧堆叠）
        p_aug: 图像增强概率
        
    Returns:
        rollout_data: 包含完整轨迹的字典
        episode_metrics: episode统计信息
    """
    # 收集原始数据
    observations = []
    actions = []
    rewards = []
    terminals = []
    masks = []
    log_probs = []
    values = []
    next_observations = []
    
    episode_rewards = []
    episode_lengths = []
    current_episode_reward = 0
    current_episode_length = 0
    
    # 重置环境
    obs, _ = env.reset()
    
    # 如果使用frame_stack，需要维护观测历史
    if frame_stack is not None and frame_stack > 1:
        obs_history = [obs] * frame_stack  # 初始化历史
    
    for step in range(rollout_length):
        # 处理frame_stack（如果需要）
        if frame_stack is not None and frame_stack > 1:
            # 堆叠帧
            if isinstance(obs, dict):
                # 处理字典类型的观测
                stacked_obs = {}
                for key, value in obs.items():
                    stacked_obs[key] = np.concatenate([h[key] for h in obs_history], axis=-1)
            else:
                # 处理数组类型的观测
                stacked_obs = np.concatenate(obs_history, axis=-1)
            current_obs = stacked_obs
        else:
            current_obs = obs
        
        # 存储当前观测（用于训练的观测）
        observations.append(current_obs)
        
        # 采样动作和计算log概率
        rng, action_rng = jax.random.split(rng)
        compound_action, log_prob = agent.sample_actions_with_logprobs(
            current_obs[None], seed=action_rng
        )
        compound_action = np.array(compound_action[0])  # 移除batch维度
        log_prob = float(log_prob[0])
        
        # 计算state value
        value = float(agent.value_infer(current_obs[None]).squeeze())
        
        # 环境交互
        next_obs, reward, terminated, truncated, info = env.step(agent.merge_actions(compound_action).copy())
        done = terminated or truncated

        # D4RL antmaze reward adjustment
        if 'antmaze' in FLAGS.env_name and (
            'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
        ):
            reward = reward - 1.0
        
        # 处理下一个观测的frame_stack
        if frame_stack is not None and frame_stack > 1:
            next_obs_history = obs_history[1:] + [next_obs]  # 滑动窗口
            if isinstance(next_obs, dict):
                stacked_next_obs = {}
                for key, value in next_obs.items():
                    stacked_next_obs[key] = np.concatenate([h[key] for h in next_obs_history], axis=-1)
            else:
                stacked_next_obs = np.concatenate(next_obs_history, axis=-1)
            current_next_obs = stacked_next_obs
        else:
            current_next_obs = next_obs
        
        # 存储数据
        actions.append(compound_action)
        rewards.append(reward)
        terminals.append(float(done))
        masks.append(1.0 - float(terminated))
        log_probs.append(log_prob)
        values.append(value)
        next_observations.append(current_next_obs)
        
        # 更新episode统计
        current_episode_reward += reward
        current_episode_length += 1
        
        # 处理episode结束
        if done:
            print('final current_episode_reward = ', current_episode_reward)  # xxx
            episode_rewards.append(current_episode_reward)
            episode_lengths.append(current_episode_length)
            current_episode_reward = 0
            current_episode_length = 0
            obs, _ = env.reset()
            # 重置观测历史
            if frame_stack is not None and frame_stack > 1:
                obs_history = [obs] * frame_stack
        else:
            obs = next_obs
            # 更新观测历史
            if frame_stack is not None and frame_stack > 1:
                obs_history = next_obs_history
    
    # 直接使用已经处理过的数据
    rollout_data = {
        'observations': np.array(observations),
        'next_observations': np.array(next_observations),
        'actions': np.array(actions),
        'rewards': np.array(rewards),
        'dones': np.array(terminals),
        'masks': np.array(masks),
        'old_log_probs': np.array(log_probs),
        'values': np.array(values),
    }
    
    # 如果需要，应用图像增强
    if p_aug is not None and p_aug > 0:
        # 创建临时dataset来应用图像增强
        temp_dataset = Dataset.create(
            observations=rollout_data['observations'],
            next_observations=rollout_data['next_observations'],
            actions=rollout_data['actions'],
            rewards=rollout_data['rewards'],
            terminals=rollout_data['dones'],
            masks=rollout_data['masks'],
        )
        temp_dataset.p_aug = p_aug
        temp_dataset.frame_stack = None  # frame_stack已经处理过了
        
        # 应用augmentation
        all_indices = np.arange(rollout_length)
        processed_batch = temp_dataset.sample(rollout_length, idxs=all_indices)
        
        # 更新rollout_data中的观测
        rollout_data['observations'] = processed_batch['observations']
        rollout_data['next_observations'] = processed_batch['next_observations']
    
    # episode统计
    episode_metrics = {}
    if episode_rewards:
        episode_metrics['episode_reward_mean'] = np.mean(episode_rewards)
        episode_metrics['episode_reward_std'] = np.std(episode_rewards)
        episode_metrics['episode_length_mean'] = np.mean(episode_lengths)
        episode_metrics['episode_length_std'] = np.std(episode_lengths)
        episode_metrics['num_episodes'] = len(episode_rewards)

    print('episode_lengths', episode_lengths)  # xxx
    
    return rollout_data, episode_metrics


def update_agent_with_rollout(agent, rollout_data, config, rng, value_only=False, agent_txs=None):
    """使用rollout数据进行AWFM更新。
    
    Args:
        agent: FQL-AWFM agent
        rollout_data: rollout数据
        config: 配置参数
        rng: 随机数生成器
        value_only: 是否仅更新value network
    Returns:
        updated_agent: 更新后的agent
        train_metrics: 训练指标
    """
    rollout_length = len(rollout_data['observations'])
    
    # 计算最后一个state的value（用于GAE计算）
    final_values = agent.network.select('value')(
        rollout_data['next_observations'][-1:] 
    ).squeeze()
    
    # 添加final value到values中用于GAE计算
    all_values = np.concatenate([rollout_data['values'], [float(final_values)]])
    next_values = all_values[1:]  # V(s_{t+1})
    
    # 使用完整rollout计算GAE
    from utils.ppo_utils import compute_gae, normalize_advantages
    advantages, returns = compute_gae(
        rollout_data['rewards'],
        rollout_data['values'],
        next_values,
        rollout_data['dones'],
        gamma=config['discount'],
        gae_lambda=config['gae_lambda']
    )
    
    # 标准化advantages
    advantages = normalize_advantages(advantages)
    
    # 准备训练数据
    train_data = {
        **rollout_data,
        'advantages': advantages,
        'returns': returns,
    }
    
    all_metrics = {}
    
    # 多个epoch的AWFM更新
    # print('\nlr = ', agent.network.tx.lr,'\n')  # xxx
    for epoch in tqdm.tqdm(range(FLAGS.ppo_epochs), desc="PPO Epochs", leave=False):
        # 随机打乱数据
        indices = np.random.permutation(rollout_length)
        
        # 分批更新
        for start_idx in tqdm.tqdm(range(0, rollout_length, FLAGS.minibatch_size), 
                                  desc=f"Epoch {epoch+1} Batches", leave=False):
            end_idx = min(start_idx + FLAGS.minibatch_size, rollout_length)
            batch_indices = indices[start_idx:end_idx]
            
            # 构造minibatch
            minibatch = {k: v[batch_indices] for k, v in train_data.items()}

            # 自适应调整学习率
            current_log_probs = agent.compute_log_probs(minibatch['observations'], minibatch['actions'])
            KL = float(np.mean(minibatch['old_log_probs'] - np.array(current_log_probs)))
            print('KL = ', KL)  # xxx
            if config['adaptive_lr']:
                if KL > 1.5 * config['desired_KL']:
                    new_lr = agent_txs['actor'].lr * 0.9
                    agent_txs['actor'].lr = jnp.clip(new_lr, 0, 1e-4)
                elif KL < 0.5 * config['desired_KL']:
                    new_lr = agent_txs['actor'].lr * 1.1
                    agent_txs['actor'].lr = jnp.clip(new_lr, 0, 1e-4)
                    
            all_metrics['lr'] = agent_txs['actor'].lr
            all_metrics['KL'] = KL

            # 更新agent
            rng, update_rng = jax.random.split(rng)
            if value_only:
                agent, update_info = agent.update_value(minibatch)
            else:
                agent, update_info = agent.update_online(minibatch)
            
            # 累积metrics（只保存最后一次更新的metrics）
            if start_idx + FLAGS.minibatch_size >= rollout_length:
                all_metrics.update(update_info)

    return agent, all_metrics

def reset_tx(agent, config, offline=False):
    txs = {
        'value': optax.adam(learning_rate=config['lr_value']),
        'actor': ManualLRWrapper(optax.adam, lr=config['lr']) if not offline else optax.adam(learning_rate=config['lr_offline']),
        'other': optax.adam(learning_rate=config['lr_value']),
        # 如需冻结 target_critic，可加：
        # 'frozen': optax.set_to_zero(),
    }

    params = agent.network.params
    flat = flatten_dict(params, sep='/')

    labels_flat = {}
    for k in flat.keys():
        root = k.split('/')[0]
        if root == 'modules_value':
            labels_flat[k] = 'value'
        elif root == 'modules_flow_policy':
            labels_flat[k] = 'actor'
        # elif root == 'modules_target_critic':
        #     labels_flat[k] = 'frozen'
        else:
            labels_flat[k] = 'other'

    param_labels = unflatten_dict({tuple(k.split('/')): v for k, v in labels_flat.items()})
    new_tx = optax.multi_transform(txs, param_labels)

    new_network = agent.network.replace(
        tx=new_tx,
        opt_state=new_tx.init(agent.network.params),
    )
    return agent.replace(network=new_network), txs

def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    
    setup_wandb(project=FLAGS.project, group=FLAGS.run_group, name=exp_name, mode="offline", wandb_output_dir=FLAGS.save_dir)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Make environment and datasets.
    config = FLAGS.agent
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=FLAGS.frame_stack)
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up datasets (only for agent initialization).
    # note: 目前train_dataset仅仅用于agent初始化，后续用于PPO训练是用在线数据
    train_dataset = Dataset.create(**train_dataset)
    
    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack

    # Create agent using example data.
    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Restore agent.
    if FLAGS.restore_path is not None and FLAGS.restore_remark is None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch, remark=FLAGS.restore_remark)
        agent, agent_txs = reset_tx(agent, config, offline=True)
        print('reset tx done')


    # Train agent with PPO rollouts.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()
    

    # Offline Training
    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + 1), smoothing=0.1, dynamic_ncols=True):
        batch = train_dataset.sample(config['batch_size'])
        batch['actions'] = agent.double_actions(batch['actions'])
        agent, update_info = agent.update_offline(batch)

        if i % FLAGS.log_interval_offline == 0:
            train_metrics = {f'offline_training/{k}': v for k, v in update_info.items()}
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        if FLAGS.eval_interval_offline != 0 and (i == 1 or i % FLAGS.eval_interval_offline == 0):
            renders = []
            eval_metrics = {}
            eval_info, trajs, cur_renders = evaluate(
                agent=agent,
                env=eval_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            renders.extend(cur_renders)
            for k, v in eval_info.items():
                eval_metrics[f'offline_evaluation/{k}'] = v

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if i % FLAGS.save_interval_offline == 0:
            save_agent(agent, FLAGS.save_dir, i)

    
    rollout_rng = jax.random.PRNGKey(FLAGS.seed + 1)

    # 重置优化器，使用分别设置的学习率，及actor的可调学习率
    agent, agent_txs = reset_tx(agent, config, offline=False)
    
    # Restore agent.  # todo
    if FLAGS.restore_path is not None and FLAGS.restore_remark is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch, remark=FLAGS.restore_remark)        
    agent, agent_txs = reset_tx(agent, config, offline=False)  # 重新重置，避免恢复时ManualLRWrapper被覆盖
    print('reset tx done')

    # Value Training
    value_rollouts = (FLAGS.value_steps - 1) // FLAGS.rollout_length + 1

    # AWFM training
    online_rollouts = (FLAGS.online_steps - 1) // FLAGS.rollout_length + 1
    
    total_env_steps = FLAGS.offline_steps
    total_rollouts = value_rollouts + online_rollouts

    # Online Training
    eval_nums = total_env_steps // FLAGS.eval_interval
    log_nums = total_env_steps // FLAGS.log_interval
    save_nums = total_env_steps // FLAGS.save_interval

    train_online = value_rollouts == 0
    for rollout_idx in tqdm.tqdm(range(1, total_rollouts + 1), smoothing=0.1, dynamic_ncols=True):
        # save when value training is done
        if not train_online and rollout_idx > value_rollouts:
            print('value training done')
            save_agent(agent, FLAGS.save_dir, total_env_steps, remark='value_done')
        train_online = rollout_idx > value_rollouts
        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (total_env_steps // FLAGS.eval_interval > eval_nums) and train_online:
            eval_nums = total_env_steps // FLAGS.eval_interval
            renders = []
            eval_metrics = {}
            eval_info, trajs, cur_renders = evaluate(
                agent=agent,
                env=eval_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            renders.extend(cur_renders)
            for k, v in eval_info.items():
                eval_metrics[f'online_evaluation/{k}'] = v

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            wandb.log(eval_metrics, step=total_env_steps)
            eval_logger.log(eval_metrics, step=total_env_steps)

        # 收集rollout
        rollout_rng, collect_rng = jax.random.split(rollout_rng)
        rollout_data, episode_metrics = collect_rollout(
            agent, env, FLAGS.rollout_length, collect_rng, FLAGS.frame_stack, FLAGS.p_aug
        )
        total_env_steps += FLAGS.rollout_length
        
        # 使用rollout更新agent
        rollout_rng, update_rng = jax.random.split(rollout_rng)
        agent, update_info = update_agent_with_rollout(
            agent, rollout_data, config, update_rng, value_only=not train_online, agent_txs=agent_txs
        )

        print('update_info = ', update_info)  # xxx
        print('value loss = ', update_info['value/value_loss'])  # xxx
        print('lr = ', agent_txs['actor'].lr)  # xxx


        # Log metrics.
        if FLAGS.log_interval != 0 and (total_env_steps // FLAGS.log_interval > log_nums):
            log_nums = total_env_steps // FLAGS.log_interval
            train_metrics = {f'online_training/{k}': v for k, v in update_info.items()}
            
            # Add episode metrics
            for k, v in episode_metrics.items():
                train_metrics[f'online_episode/{k}'] = v
                
            # Add timing metrics
            train_metrics['time/rollout_time'] = (time.time() - last_time)
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics['env_steps'] = total_env_steps
            train_metrics['rollout_idx'] = rollout_idx            
            last_time = time.time()
            wandb.log(train_metrics, step=total_env_steps)
            train_logger.log(train_metrics, step=total_env_steps)


        # Save agent.
        if FLAGS.save_interval != 0 and (total_env_steps // FLAGS.save_interval > save_nums) and train_online:
            save_nums = total_env_steps // FLAGS.save_interval
            save_agent(agent, FLAGS.save_dir, total_env_steps)

    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)

export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES"


# FQL-PPO
# python main_fql_ppo.py \
#   --agent=agents/fql_ppo.py \
#   --env_name=humanoidmaze-medium-navigate-singletask-task3-v0 \
#   --project=fqlppo-humanoidmaze-medium-navigate-singletask-task3-v0 \
#   --offline_steps=1000000 \
#   --value_steps=400000 \
#   --online_steps=4000000 \
#   --rollout_length=8192 \
#   --ppo_epochs=10 \
#   --minibatch_size=256 \
#   --eval_episodes=50 \
#   --agent.alpha=10 \
#   --agent.compress_coef=0.02 \
#   --agent.discount=0.995 \
#   --agent.lr=1e-6 \
#   --agent.lr_offline=1e-4 \
#   --agent.lr_critic=3e-4 \
#   --agent.normalize_q_loss=True \
  # --restore_path=/home/blimber/fql/exp/fql_ppo/Debug/sd000_20250918_121513 \
  # --restore_epoch=1000000
  
  # --env_name=antsoccer-arena-navigate-singletask-v0 \
  # --project=fqlppo-antsoccer-arena-navigate-singletask-v0 \

# FQL-AWFM
# python main_fql_awfm.py \
#   --agent=agents/fql_awfm.py \
#   --env_name=antsoccer-arena-navigate-singletask-v0 \
#   --project=fql_awfm \
#   --offline_steps=0 \
#   --value_steps=0 \
#   --online_steps=25600000 \
#   --rollout_length=8192 \
#   --ppo_epochs=10 \
#   --minibatch_size=256 \
#   --eval_episodes=50 \
#   --agent.adaptive_lr=True \
#   --agent.alpha=1 \
#   --agent.awfm_coef=1.0 \
#   --agent.compress_coef=0.01 \
#   --agent.discount=0.995 \
#   --agent.entropy_coef=0.001 \
#   --agent.lr=1e-6 \
#   --agent.lr_offline=0.0 \
#   --agent.lr_value=0.0 \
#   --restore_path=/home/blimber/fql/exp/fql_AWFM/Debug/sd000_20250919_105313 \
#   --restore_epoch=401408 \
#   --restore_remark=value_done

# test
# python test.py \
#   --agent=agents/fql_ppo.py \
#   --env_name=antsoccer-arena-navigate-singletask-v0 \
#   --eval_episodes=50 \
#   --agent.discount=0.995
#   --restore_path=/root/blimber/flowq/fql/exp/fql_ppo/Debug/sd000_20250910_042834 \
#   --restore_epoch=1000000

# FQL on OGBench antsoccer-arena (offline RL)
python main.py --env_name=humanoidmaze-medium-navigate-singletask-task3-v0 --project=fql-humanoidmaze-medium-navigate-singletask-task3-v0 --agent.discount=0.995 --agent.alpha=10 --offline_steps=1000000 --online_steps=1000000

# # FQL on OGBench visual-cube-single (offline RL)
# python main.py --env_name=visual-cube-single-play-singletask-task1-v0 --offline_steps=500000 --agent.alpha=300 --agent.encoder=impala_small --p_aug=0.5 --frame_stack=3

# # FQL on OGBench scene (offline-to-online RL)
# python main.py --env_name=scene-play-singletask-v0 --online_steps=1000000 --agent.alpha=300


# python main_tt.py --env_name=antsoccer-arena-navigate-singletask-v0 --agent.discount=0.995  --agent.alpha=10 #--eval_episodes=5 --offline_steps=10000 --online_steps=10000
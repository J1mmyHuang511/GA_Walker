import os
import time
import warnings

import gymnasium as gym
import numpy as np

from brain import RobotBrain


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ===================== 回放参数 =====================
# 想看第几代，就改这里。例如 GENERATION = 120 会读取 gen_120.npy。
# 如果想看当前保存的最佳基因，把 USE_HALL_OF_FAME 改成 True。
RECORDS_DIR = "dna_generalist_records"
GENERATION = 260
USE_HALL_OF_FAME = False

ENV_ID = "BipedalWalkerHardcore-v3"
MAP_SEED =18
SLEEP_AFTER_END = 1.0


def get_gene_path():
    """根据上面的参数，生成要读取的 DNA 文件路径。"""
    if USE_HALL_OF_FAME:
        return os.path.join(RECORDS_DIR, "hall_of_fame.npy")
    return os.path.join(RECORDS_DIR, f"gen_{GENERATION}.npy")


def replay_gene(gene):
    """打开可视化窗口，播放指定 DNA 在固定地图上的行走过程。"""
    env = gym.make(ENV_ID, render_mode="human")
    brain = RobotBrain()
    obs, _ = env.reset(seed=MAP_SEED)

    total_reward = 0.0
    steps = 0

    while True:
        action = brain.forward(obs, gene)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        steps += 1

        if terminated or truncated:
            break

    env.close()
    print(f"回放结束 | 地图种子={MAP_SEED} | 原始分={total_reward:.2f} | 步数={steps}")
    time.sleep(SLEEP_AFTER_END)


def main():
    gene_path = get_gene_path()
    if not os.path.exists(gene_path):
        print(f"没有找到 DNA 文件：{gene_path}")
        print("请确认 dna_generalist_records 文件夹里有对应的 gen_代数.npy 文件。")
        return

    print(f"正在读取 DNA：{gene_path}")
    gene = np.load(gene_path)
    replay_gene(gene)


if __name__ == "__main__":
    main()

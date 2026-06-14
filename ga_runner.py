import multiprocessing as mp
import os
import warnings

import gymnasium as gym
import numpy as np

from brain import RobotBrain

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ===================== 基本参数 =====================

# 想改训练规模时，直接改这里即可，不需要命令行参数。
ENV_ID = "BipedalWalkerHardcore-v3"
POP_SIZE = 128
GENERATIONS = 800
TRAIN_SEEDS = list(range(32))
SEEDS_PER_GENERATION = 3
WORKERS = max(1, mp.cpu_count() - 1)

RECORDS_DIR = "dna_generalist_records"
WARM_START_DNA = "第一次成功的所有dna\\hall_of_fame.npy"
SAVE_INTERVAL = 10

ELITE_COUNT = 12
IMMIGRANT_FRACTION = 0.15
MUTATION_RATE = 0.10
MUTATION_STRENGTH = 0.22
PATIENCE = 40
RANDOM_SEED = 2026

# ===================== 评分权重 =====================

# 原始 reward 不够鼓励“越障后继续向右走”，所以额外加入前进距离和激光雷达相关奖励。
PROGRESS_WEIGHT = 18.0
SPEED_WEIGHT = 90.0
STALL_PENALTY = 80.0
LOW_PROGRESS_THRESHOLD = 6.0
OBSTACLE_LIDAR_THRESHOLD = 0.65
OBSTACLE_PROGRESS_WEIGHT = 35.0
OBSTACLE_STALL_PENALTY = 70.0


def get_x(env):
    """读取 walker 身体中心的 x 坐标，用来判断它实际向右走了多远。"""
    return float(env.unwrapped.hull.position[0])


def make_initial_population(brain, rng):
    """生成初始种群；如果有旧冠军 DNA，就用它和轻微变异体热启动。"""
    scale = np.sqrt(2.0 / (brain.input_size + brain.output_size))
    population = rng.normal(0.0, scale, size=(POP_SIZE, brain.gene_length))

    if os.path.exists(WARM_START_DNA):
        base_gene = np.load(WARM_START_DNA)
        population[0] = base_gene
        seeded_count = min(POP_SIZE, max(ELITE_COUNT, POP_SIZE // 4))
        for i in range(1, seeded_count):
            noise = rng.normal(0.0, MUTATION_STRENGTH, size=brain.gene_length)
            mask = rng.random(brain.gene_length) < MUTATION_RATE
            population[i] = base_gene + noise * mask

    return population


def run_episode(gene, seed):
    """让一个 DNA 在一张地图上跑一局，并返回塑形后的训练分数。"""
    env = gym.make(ENV_ID)
    brain = RobotBrain()
    obs, _ = env.reset(seed=int(seed))

    start_x = get_x(env)
    prev_x = start_x
    total_reward = 0.0
    steps = 0
    low_speed_steps = 0
    obstacle_pressure_sum = 0.0
    obstacle_progress = 0.0
    obstacle_stall_sum = 0.0

    while True:
        action = brain.forward(obs, gene)
        obs, reward, terminated, truncated, _ = env.step(action)

        current_x = get_x(env)
        step_progress = max(0.0, current_x - prev_x)
        prev_x = current_x

        total_reward += float(reward)
        steps += 1

        forward_speed = float(obs[2])
        if forward_speed < 0.05:
            low_speed_steps += 1

        # obs[14:19] 是前方激光雷达。值越小，通常代表前方地形/障碍越近。
        front_lidar_mean = float(np.mean(obs[14:19]))
        obstacle_pressure = float(
            np.clip(
                (OBSTACLE_LIDAR_THRESHOLD - front_lidar_mean) / OBSTACLE_LIDAR_THRESHOLD,
                0.0,
                1.0,
            )
        )
        obstacle_pressure_sum += obstacle_pressure
        obstacle_progress += step_progress * obstacle_pressure
        if forward_speed < 0.05:
            obstacle_stall_sum += obstacle_pressure

        if terminated or truncated:
            break

    progress = max(0.0, get_x(env) - start_x)
    env.close()

    avg_speed = progress / max(1, steps)
    stall_ratio = low_speed_steps / max(1, steps)
    obstacle_ratio = obstacle_pressure_sum / max(1, steps)
    obstacle_stall_ratio = obstacle_stall_sum / max(0.001, obstacle_pressure_sum)

    score = (
        total_reward
        + PROGRESS_WEIGHT * progress
        + SPEED_WEIGHT * avg_speed
        + OBSTACLE_PROGRESS_WEIGHT * obstacle_progress
        - STALL_PENALTY * stall_ratio
        - OBSTACLE_STALL_PENALTY * obstacle_stall_ratio * obstacle_ratio
    )

    # 如果一张图上几乎没往前走，说明它可能在原地抖动或刚起步就摔倒。
    if progress < LOW_PROGRESS_THRESHOLD:
        score -= STALL_PENALTY * (
            1.0 + (LOW_PROGRESS_THRESHOLD - progress) / LOW_PROGRESS_THRESHOLD
        )

    return score


def evaluate_gene(task):
    """一个 DNA 要在多张地图上都跑得动，才算真的好。"""
    index, gene, seeds = task
    scores = np.array([run_episode(gene, seed) for seed in seeds], dtype=float)

    mean_score = float(np.mean(scores))
    min_score = float(np.min(scores))
    std_score = float(np.std(scores))
    fitness = mean_score + 0.20 * min_score - 0.08 * std_score

    return index, fitness


def evaluate_population(population, seeds):
    tasks = [(i, population[i], seeds) for i in range(len(population))]
    if WORKERS <= 1:
        results = [evaluate_gene(task) for task in tasks]
    else:
        with mp.Pool(processes=WORKERS) as pool:
            results = pool.map(evaluate_gene, tasks)

    results.sort(key=lambda item: item[0])
    return np.array([fitness for _, fitness in results], dtype=float)


def select_parent(population, fitnesses, rng):
    """锦标赛选择：随机挑几个，选其中分数最高的当父代。"""
    choices = rng.choice(len(population), size=4, replace=False)
    best = choices[int(np.argmax(fitnesses[choices]))]
    return population[best]


def make_child(parent_a, parent_b, rng, mutation_rate, mutation_strength):
    """交叉两个父代 DNA，再加入少量随机变异。"""
    mask = rng.random(parent_a.shape[0]) < 0.5
    child = np.where(mask, parent_a, parent_b).copy()

    mutation_mask = rng.random(child.shape[0]) < mutation_rate
    child[mutation_mask] += rng.normal(0.0, mutation_strength, size=int(mutation_mask.sum()))
    return child


def build_next_population(population, fitnesses, best_gene, rng, generation):
    """保留精英、加入随机新个体，再用交叉变异补满下一代。"""
    progress = generation / max(1, GENERATIONS - 1)
    mutation_strength = MUTATION_STRENGTH * (1.0 - 0.50 * progress)
    mutation_rate = MUTATION_RATE * (1.0 - 0.30 * progress)

    elite_indices = np.argsort(fitnesses)[-ELITE_COUNT:][::-1]
    new_population = [population[i].copy() for i in elite_indices]
    new_population.append(best_gene.copy())

    scale = np.sqrt(2.0 / (24 + 4))
    immigrant_count = int(round(POP_SIZE * IMMIGRANT_FRACTION))
    for _ in range(immigrant_count):
        new_population.append(rng.normal(0.0, scale, size=population.shape[1]))

    while len(new_population) < POP_SIZE:
        parent_a = select_parent(population, fitnesses, rng)
        parent_b = select_parent(population, fitnesses, rng)
        new_population.append(make_child(parent_a, parent_b, rng, mutation_rate, mutation_strength))

    return np.array(new_population[:POP_SIZE])


# ===================== 新增：回放函数 =====================


def show_champion(gene, seed):
    """在主线程弹窗，单独展示当前最佳机器人的风采"""
    print(f"\n[视频回放] 正在展示当前代冠军的英姿，地图种子={seed} ...")
    env = gym.make(ENV_ID, render_mode="human")
    brain = RobotBrain()
    obs, _ = env.reset(seed=int(seed))

    while True:
        action = brain.forward(obs, gene)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    env.close()
    print("[视频回放] 结束，继续后台训练。\n")


def main():
    os.makedirs(RECORDS_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    brain = RobotBrain()
    population = make_initial_population(brain, rng)

    best_gene = None
    best_score = -np.inf
    stagnant_generations = 0

    for generation in range(GENERATIONS):
        seeds = sorted(rng.choice(TRAIN_SEEDS, size=SEEDS_PER_GENERATION, replace=False).tolist())
        fitnesses = evaluate_population(population, seeds)

        generation_best_index = int(np.argmax(fitnesses))
        generation_best_score = float(fitnesses[generation_best_index])
        generation_mean_score = float(np.mean(fitnesses))

        if generation_best_score > best_score + 0.01:
            best_score = generation_best_score
            best_gene = population[generation_best_index].copy()
            stagnant_generations = 0
            np.save(os.path.join(RECORDS_DIR, "hall_of_fame.npy"), best_gene)
        else:
            stagnant_generations += 1

        if generation % SAVE_INTERVAL == 0:
            np.save(
                os.path.join(RECORDS_DIR, f"gen_{generation}.npy"),
                population[generation_best_index],
            )

        print(
            f"第{generation:04d}代 | 地图种子={seeds} | "
            f"最高分={generation_best_score:8.2f} | "
            f"平均分={generation_mean_score:8.2f} | "
            f"停滞={stagnant_generations:02d}"
        )

        # ===================== 新增：每隔 20 代回放一次 =====================
        if generation % 20 == 0:
            # 播放当前代最强个体的画面
            show_champion(population[generation_best_index], seeds[0])

        if stagnant_generations >= PATIENCE:
            stagnant_generations = 0
            random_count = POP_SIZE // 3
            scale = np.sqrt(2.0 / (brain.input_size + brain.output_size))
            population[-random_count:] = rng.normal(
                0.0, scale, size=(random_count, brain.gene_length)
            )

        population = build_next_population(population, fitnesses, best_gene, rng, generation)


if __name__ == "__main__":
    main()
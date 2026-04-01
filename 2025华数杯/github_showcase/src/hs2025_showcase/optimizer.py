from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class GAConfig:
    population_size: int = 160
    generations: int = 140
    crossover_rate: float = 0.9
    mutation_rate: float = 0.15
    mutation_sigma: float = 0.08
    elite_ratio: float = 0.08
    tournament_size: int = 3
    random_seed: int = 20260331


@dataclass
class OptimizationResult:
    best_normalized: np.ndarray
    best_real: np.ndarray
    best_fitness: float
    history: pd.DataFrame
    trajectory_normalized: np.ndarray
    trajectory_real: np.ndarray


class GeneticOptimizer:
    """Vectorized genetic optimizer on normalized search space [0, 1]^d."""

    def __init__(
        self,
        objective: Callable[[np.ndarray], np.ndarray],
        bounds: np.ndarray,
        config: GAConfig,
    ):
        self.objective = objective
        self.bounds = np.asarray(bounds, dtype=float)
        self.config = config
        self.dim = self.bounds.shape[0]
        self.rng = np.random.default_rng(config.random_seed)

    def _initialize_population(self) -> np.ndarray:
        pop = np.zeros((self.config.population_size, self.dim), dtype=float)
        for j in range(self.dim):
            bins = (np.arange(self.config.population_size) + self.rng.random(self.config.population_size))
            bins = bins / self.config.population_size
            self.rng.shuffle(bins)
            pop[:, j] = bins
        return pop

    def _decode(self, x_norm: np.ndarray) -> np.ndarray:
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        return lower + x_norm * (upper - lower)

    def _evaluate(self, pop_norm: np.ndarray) -> np.ndarray:
        real = self._decode(pop_norm)
        return np.asarray(self.objective(real), dtype=float)

    def _tournament_selection(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.integers(0, len(pop), size=(len(pop), self.config.tournament_size))
        sampled_fitness = fitness[idx]
        winners = idx[np.arange(len(pop)), np.argmax(sampled_fitness, axis=1)]
        return pop[winners]

    def _blend_crossover(self, parents: np.ndarray) -> np.ndarray:
        children = np.empty_like(parents)
        for i in range(0, len(parents), 2):
            p1 = parents[i]
            p2 = parents[(i + 1) % len(parents)]
            if self.rng.random() < self.config.crossover_rate:
                alpha = self.rng.uniform(-0.2, 1.2, size=self.dim)
                c1 = alpha * p1 + (1.0 - alpha) * p2
                c2 = alpha * p2 + (1.0 - alpha) * p1
            else:
                c1 = p1.copy()
                c2 = p2.copy()
            children[i] = np.clip(c1, 0.0, 1.0)
            if i + 1 < len(parents):
                children[i + 1] = np.clip(c2, 0.0, 1.0)
        return children

    def _mutate(self, children: np.ndarray, generation: int) -> np.ndarray:
        progress = generation / max(1, self.config.generations - 1)
        sigma = self.config.mutation_sigma * (1.0 - 0.75 * progress)
        mutation_mask = self.rng.random(children.shape) < self.config.mutation_rate
        noise = self.rng.normal(0.0, sigma, size=children.shape)
        mutated = np.where(mutation_mask, children + noise, children)
        return np.clip(mutated, 0.0, 1.0)

    def run(self) -> OptimizationResult:
        pop = self._initialize_population()
        history_rows = []
        best_norm_list = []
        best_real_list = []

        elite_count = max(1, int(self.config.population_size * self.config.elite_ratio))

        for gen in range(self.config.generations):
            fitness = self._evaluate(pop)
            order = np.argsort(fitness)[::-1]
            pop = pop[order]
            fitness = fitness[order]

            best_norm = pop[0].copy()
            best_real = self._decode(best_norm)
            best_fit = float(fitness[0])

            history_rows.append(
                {
                    "generation": gen + 1,
                    "best_fitness": best_fit,
                    "avg_fitness": float(np.mean(fitness)),
                    "std_fitness": float(np.std(fitness)),
                    "best_T": float(best_real[0]),
                    "best_H": float(best_real[1]),
                    "best_SC": float(best_real[2]),
                }
            )
            best_norm_list.append(best_norm)
            best_real_list.append(best_real)

            elites = pop[:elite_count].copy()
            parents = self._tournament_selection(pop, fitness)
            children = self._blend_crossover(parents)
            children = self._mutate(children, generation=gen)

            pop = np.vstack([elites, children[: self.config.population_size - elite_count]])

        final_fitness = self._evaluate(pop)
        final_idx = int(np.argmax(final_fitness))
        final_best_norm = pop[final_idx].copy()
        final_best_real = self._decode(final_best_norm)
        final_best_fitness = float(final_fitness[final_idx])

        history = pd.DataFrame(history_rows)
        return OptimizationResult(
            best_normalized=final_best_norm,
            best_real=final_best_real,
            best_fitness=final_best_fitness,
            history=history,
            trajectory_normalized=np.vstack(best_norm_list),
            trajectory_real=np.vstack(best_real_list),
        )

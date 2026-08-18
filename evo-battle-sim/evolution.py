"""
Genetic algorithm: turns one generation's (fitness, Genome) results into the
next generation's population of Genomes.

Implements tournament selection, uniform crossover, gaussian mutation,
elitism, fitness-sharing niching (so multiple distinct strategies can
coexist instead of the population collapsing onto one), diversity-adaptive
mutation strength, and a stagnation-escape mechanism that injects a mix of
fresh random and macro-mutated individuals if the best-ever fitness hasn't
improved in a while.
"""

import random

import numpy as np

import config
from neural_network import NeuralNetwork


class Genome:
    """A lightweight container for one individual's heritable material: its
    network weights (flat vector) and its lineage color. Agents are built
    from Genomes at the start of each generation (see main.py)."""

    __slots__ = ("weights", "color")

    def __init__(self, weights, color):
        self.weights = weights
        self.color = color


class Evolution:
    """Owns the genetic algorithm plus the run's fitness history/stagnation state."""

    def __init__(self):
        self.generation = 0
        self.best_fitness_ever = -float("inf")
        self.generations_since_improvement = 0
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.diversity_history = []
        self.last_stagnation_triggered = False
        self.last_diversity = 0.0
        self.last_mutation_boost = 1.0

    # ------------------------------------------------------------------
    def random_genome(self) -> Genome:
        weights = NeuralNetwork.random_flat_weights(
            config.N_INPUTS, config.HIDDEN_LAYER_SIZE, config.N_OUTPUTS
        )
        color = tuple(random.randint(40, 255) for _ in range(3))
        return Genome(weights, color)

    # ------------------------------------------------------------------
    def tournament_select(self, pool):
        """`pool` is a list of (fitness, Genome); fitness here may be either
        raw fitness or a niche-shared fitness (see shared_fitness_pool) --
        whichever the caller wants selection pressure to be based on. Returns
        the winning Genome of a random k-way tournament."""
        contenders = random.sample(pool, min(config.TOURNAMENT_SIZE, len(pool)))
        return max(contenders, key=lambda pair: pair[0])[1]

    def crossover(self, parent_a: Genome, parent_b: Genome) -> Genome:
        """Uniform crossover on the flattened weight vectors: each weight is
        independently taken from parent A or B. Color is the average of both
        parents' colors plus a small random jitter, so lineages are visually
        traceable as they spread through the population."""
        mask = np.random.rand(len(parent_a.weights)) < 0.5
        child_weights = np.where(mask, parent_a.weights, parent_b.weights).astype(np.float32)

        child_color = tuple(
            int(np.clip(
                (parent_a.color[i] + parent_b.color[i]) / 2
                + random.randint(-config.COLOR_JITTER, config.COLOR_JITTER),
                0, 255
            ))
            for i in range(3)
        )
        return Genome(child_weights, child_color)

    def mutate(self, genome: Genome, rate: float = None, magnitude: float = None) -> Genome:
        """Gaussian mutation: `rate` controls what fraction of weights are
        touched, `magnitude` controls the stddev of the noise added to each
        one touched. Both default to the static config values, but
        next_generation() normally passes in the diversity-adjusted
        "effective" rate/magnitude for the generation instead (see
        adaptive_mutation_params) so exploration strength responds to how
        converged the population currently is.

        Also applies WEIGHT_DECAY_RATE (a small pull toward zero, before the
        noise) and WEIGHT_CLIP (a hard magnitude backstop, after the noise)
        -- see config.py for the full rationale. Every genome that passes
        through mutate() is, by construction, an offspring (elites are
        copied directly in next_generation() and never call this), so this
        is exactly the "offspring only" scope the config comments describe.
        """
        rate = config.MUTATION_RATE if rate is None else rate
        magnitude = config.MUTATION_MAGNITUDE if magnitude is None else magnitude

        weights = genome.weights.copy()
        weights *= (1.0 - config.WEIGHT_DECAY_RATE)
        mutate_mask = np.random.rand(len(weights)) < rate
        noise = np.random.normal(0.0, magnitude, size=len(weights)).astype(np.float32)
        weights[mutate_mask] += noise[mutate_mask]
        np.clip(weights, -config.WEIGHT_CLIP, config.WEIGHT_CLIP, out=weights)
        genome.weights = weights
        return genome

    # ------------------------------------------------------------------
    # Diversity + niching
    # ------------------------------------------------------------------
    @staticmethod
    def _pairwise_rms_distances(ranked):
        """ranked: list of (fitness, Genome). Returns an (n, n) matrix where
        entry [i, j] is the RMS per-weight distance between genome i and j
        (0 on the diagonal). RMS (rather than raw Euclidean) so the distance
        scale is comparable regardless of how many weights the network has."""
        weights = np.stack([genome.weights for _, genome in ranked]).astype(np.float32)
        diffs = weights[:, None, :] - weights[None, :, :]
        return np.sqrt(np.mean(diffs ** 2, axis=2))

    def population_diversity(self, dist_matrix) -> float:
        """Mean pairwise RMS weight distance across the population, excluding
        self-comparisons. A freshly-randomized population (uniform(-1, 1)
        weights) scores ~0.82; a population that has fully converged onto one
        genome scores ~0. This is the number that actually tells you whether
        the gene pool is exploring different strategies or has collapsed onto
        one -- fitness numbers alone can't distinguish that."""
        n = dist_matrix.shape[0]
        if n < 2:
            return 0.0
        return float((dist_matrix.sum()) / (n * (n - 1)))

    def adaptive_mutation_params(self, diversity: float):
        """Scale MUTATION_RATE/MUTATION_MAGNITUDE up as diversity falls, so
        exploration automatically re-intensifies exactly when the population
        is at risk of premature convergence, instead of staying constant
        forever (which is a big part of why the plateau looked permanent)."""
        diversity_ratio = min(diversity / config.DIVERSITY_REFERENCE, 1.0)
        boost = 1.0 + (1.0 - diversity_ratio) * (config.MUTATION_BOOST_MAX - 1.0)
        rate = min(config.MUTATION_RATE * boost, config.MUTATION_RATE_CEILING)
        magnitude = min(config.MUTATION_MAGNITUDE * boost, config.MUTATION_MAGNITUDE_CEILING)
        return rate, magnitude, boost

    def shared_fitness_pool(self, ranked, dist_matrix):
        """Fitness sharing (Goldberg & Richardson): returns a list of
        (shared_fitness, Genome) aligned index-for-index with `ranked`, for
        use as the *selection* pool only (elitism/logging/hall-of-fame still
        use raw fitness in `ranked` -- we still want to keep and report the
        actual best performer, not the niche-adjusted one).

        Each individual's fitness is divided by its "niche count": how many
        genomes (including itself) sit within SHARING_SIGMA of it in weight
        space. A genome that is one-of-a-kind keeps its full fitness for
        selection purposes; a genome that's one of 15 near-identical copies
        gets its selection-fitness cut to roughly 1/15th. This is what lets
        multiple distinct strategies coexist instead of the whole population
        collapsing onto whichever one currently scores highest.
        """
        sharing = np.clip(
            1.0 - (dist_matrix / config.SHARING_SIGMA) ** config.SHARING_ALPHA, 0.0, None
        )
        niche_counts = sharing.sum(axis=1)  # includes self (distance 0 -> sharing 1)
        return [
            (fitness / max(niche_counts[i], 1e-6), genome)
            for i, (fitness, genome) in enumerate(ranked)
        ]

    # ------------------------------------------------------------------
    def next_generation(self, genomes_with_fitness):
        """
        genomes_with_fitness: list of (fitness, Genome) covering every
        individual that was part of the population this generation
        (including ones that died mid-generation).

        Returns: (next_genomes, stats) where next_genomes is a list of
        Genome of length POPULATION_SIZE and stats is a dict describing
        what happened this generation (for logging/HUD).
        """
        ranked = sorted(genomes_with_fitness, key=lambda pair: pair[0], reverse=True)
        best_fitness = ranked[0][0]
        avg_fitness = sum(f for f, _ in ranked) / len(ranked)

        self.best_fitness_history.append(best_fitness)
        self.avg_fitness_history.append(avg_fitness)

        # --- diversity + niching (computed once, reused for both) ---
        dist_matrix = self._pairwise_rms_distances(ranked)
        diversity = self.population_diversity(dist_matrix)
        self.diversity_history.append(diversity)
        mutation_rate, mutation_magnitude, mutation_boost = self.adaptive_mutation_params(diversity)
        selection_pool = self.shared_fitness_pool(ranked, dist_matrix)
        self.last_diversity = diversity
        self.last_mutation_boost = mutation_boost

        if best_fitness > self.best_fitness_ever + 1e-6:
            self.best_fitness_ever = best_fitness
            self.generations_since_improvement = 0
        else:
            self.generations_since_improvement += 1

        trigger_stagnation_escape = self.generations_since_improvement >= config.STAGNATION_GENERATIONS
        self.last_stagnation_triggered = trigger_stagnation_escape
        if trigger_stagnation_escape:
            # Give the population a fresh window to prove improvement before
            # escaping again.
            self.generations_since_improvement = 0

        next_gen = []

        # --- elitism: copy the top performers over untouched ---
        for _, genome in ranked[:config.ELITISM_COUNT]:
            next_gen.append(Genome(genome.weights.copy(), genome.color))

        # --- stagnation escape: inject a batch of fresh blood ---
        # Split between pure-random genomes (genuine novelty) and heavily
        # macro-mutated copies of current elites (structured novelty: keeps
        # proven-useful substructure but perturbs it hard). Pure-random alone
        # almost never survives a tournament against an already-tuned
        # population -- it just gets crushed within a generation or two
        # without ever contributing genes, which is why the old
        # stagnation-escape mostly looked cosmetic. Macro-mutants start from
        # a competitive baseline, so the injected diversity actually has a
        # chance to persist and recombine instead of vanishing immediately.
        n_fresh = 0
        if trigger_stagnation_escape:
            n_fresh = max(1, int(round(config.POPULATION_SIZE * config.FRESH_BLOOD_FRACTION)))
            n_random = max(1, int(round(n_fresh * config.FRESH_BLOOD_RANDOM_SHARE)))
            for i in range(n_fresh):
                if len(next_gen) >= config.POPULATION_SIZE:
                    break
                if i < n_random or len(ranked) == 0:
                    next_gen.append(self.random_genome())
                else:
                    base_genome = ranked[random.randint(0, min(4, len(ranked) - 1))][1]
                    mutant = Genome(base_genome.weights.copy(), base_genome.color)
                    next_gen.append(self.mutate(
                        mutant,
                        rate=config.MUTATION_RATE_CEILING,
                        magnitude=config.MUTATION_MAGNITUDE_CEILING,
                    ))

        # --- fill the rest via tournament selection + crossover + mutation ---
        # Selection uses the niche-shared fitness pool (so being genuinely
        # different is rewarded, not just being currently-best), and mutation
        # uses this generation's diversity-adjusted rate/magnitude.
        while len(next_gen) < config.POPULATION_SIZE:
            parent_a = self.tournament_select(selection_pool)
            parent_b = self.tournament_select(selection_pool)
            attempts = 0
            while parent_b is parent_a and attempts < 3 and len(selection_pool) > 1:
                parent_b = self.tournament_select(selection_pool)
                attempts += 1
            child = self.crossover(parent_a, parent_b)
            child = self.mutate(child, rate=mutation_rate, magnitude=mutation_magnitude)
            next_gen.append(child)

        stats = {
            "best_fitness": best_fitness,
            "avg_fitness": avg_fitness,
            "diversity": diversity,
            "mutation_rate_effective": mutation_rate,
            "mutation_magnitude_effective": mutation_magnitude,
            "mutation_boost": mutation_boost,
            "stagnation_triggered": trigger_stagnation_escape,
            "fresh_injected": n_fresh,
        }
        self.generation += 1
        return next_gen, stats

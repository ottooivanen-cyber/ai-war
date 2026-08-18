"""
headless_trial.py: the one piece of trial-simulation logic that must be
safely picklable and importable in a separate OS process -- see
main.Simulation._run_trials_parallel, which dispatches these to a
ProcessPoolExecutor for NON-DISPLAYED generations only (see
DISPLAY_EVERY_N_GENERATIONS in config.py). Deliberately has ZERO pygame
dependency: worker processes have no display, and importing pygame in
every worker process for code that never touches it would be wasteful and
conceptually muddled -- keeping this module import-light also makes worker
process startup (already the dominant fixed cost of multiprocessing on
Windows, which uses spawn) as cheap as it can be.

The displayed generation's own trials (trial 0 rendered + trials 1..K-1
headless) never call into this module -- they keep running sequentially on
the main process via main.Simulation._run_trial, fully unaffected by
anything here, always at full simulated fidelity (dt=1/FPS). See
FAST_FORWARD_DT_MULTIPLIER in config.py for why: only non-displayed
generations may use a coarser dt, and the displayed generation must never
do so.
"""
import random

import numpy as np

import config
from agent import Agent
from neural_network import NeuralNetwork
from world import World


def run_headless_trial(genome_weights, genome_colors, seed: int, dt: float):
    """Runs ONE full trial (GENERATION_DURATION of simulated agent
    lifetime, at the given dt) entirely self-contained: builds a fresh
    World, spawns Agents from the given genome weights/colors, seeds THIS
    process's random/np.random state from `seed` (so parallel workers never
    share correlated random streams -- see
    Simulation._run_trials_parallel for how `seed` is generated, a fresh
    secrets.randbits() draw per trial, independent of every other trial's
    seed and of this process's own prior random state), runs the
    simulation to completion, and returns
    ({genome_idx: fitness}, survivor_count).

    Mirrors main.Simulation._start_trial/_spawn_agent/_step_simulation_frame's
    exact operation order (world.reset() before any agent is spawned, agents
    spawned in genome-index order each drawing x then y from `random` before
    Agent.__init__ draws heading from np.random, then per-frame:
    world.update(dt) first, then each living agent's act() in list order,
    then remove/record anyone who died that frame) so that, given the SAME
    seed and dt, this produces results IDENTICAL to the original sequential
    trial loop -- verified directly (see the project's correctness-check
    harness), not just asserted by this docstring.

    Arguments are plain picklable types (list of np.ndarray, list of
    3-tuples, int, float) rather than Genome/Agent objects, so this
    function's pickling behavior when submitted to a ProcessPoolExecutor
    doesn't depend on what Genome/Agent happen to contain.
    """
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))

    # world.reset() BEFORE spawning agents -- same order as
    # main.Simulation._start_trial (world.reset() first, then
    # _spawn_agent() per genome). Both draw from the shared `random` module
    # state, so matching this order is what makes a fixed-seed run here
    # reproduce a fixed-seed sequential run bit-for-bit.
    world = World()
    world.reset()

    agents = []
    for idx, (weights, color) in enumerate(zip(genome_weights, genome_colors)):
        x = random.uniform(2, config.WORLD_WIDTH - 2)
        y = random.uniform(2, config.WORLD_HEIGHT - 2)
        brain = NeuralNetwork(config.N_INPUTS, config.HIDDEN_LAYER_SIZE, config.N_OUTPUTS, weights)
        agent = Agent(x, y, color, brain)
        agent._genome_idx = idx
        agents.append(agent)

    dead_fitness = {}
    gen_time_elapsed = 0.0
    while gen_time_elapsed < config.GENERATION_DURATION and agents:
        gen_time_elapsed += dt
        world.update(dt)
        for agent in agents:
            agent.act(world, agents, dt)
        still_alive = []
        for agent in agents:
            if agent.alive:
                still_alive.append(agent)
            else:
                extra = int(agent.energy_collected / config.DEATH_BURST_ENERGY_DIVISOR)
                world.spawn_death_burst(agent.x, agent.y, extra_count=extra)
                dead_fitness[agent._genome_idx] = agent.fitness()
        agents = still_alive

    result = dict(dead_fitness)
    for agent in agents:
        result[agent._genome_idx] = agent.fitness()
    return result, len(agents)

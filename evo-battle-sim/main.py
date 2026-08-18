"""
main.py: game loop and orchestration.

Wires together World, the Agent population, the Evolution (genetic
algorithm) engine, and the HUD, then runs the pygame event/update/render
loop. Evolution starts automatically the moment the program launches --
there is no "start" button, just Space to pause if you want to inspect a
frame.

Two features layer on top of the base per-frame loop, both purely about
rendering/pacing -- neither touches evolution.py or how fitness is computed:

  - Multi-trial fitness averaging (FITNESS_TRIALS_PER_GENERATION in
    config.py): each generation's population is run through K independent
    trials before evolution ever sees a fitness number. Trial 0 (of a
    DISPLAYED generation, see below) is rendered normally; every other
    trial runs headless.

  - Fast-forward display (DISPLAY_EVERY_N_GENERATIONS in config.py): most
    generations run entirely headless, as fast as possible; only every Nth
    generation is actually shown on screen. See _is_display_generation.
"""

import concurrent.futures
import math
import os
import random
import secrets
import time

import numpy as np
import pygame

import config
from agent import Agent
from evolution import Evolution, Genome
from headless_trial import run_headless_trial
from hud import HUD
from neural_network import NeuralNetwork
from world import World


class Simulation:
    def __init__(self):
        if config.RANDOM_SEED is not None:
            random.seed(config.RANDOM_SEED)
            np.random.seed(config.RANDOM_SEED)

        pygame.init()
        pygame.display.set_caption("Evolutionary AI Battle Simulation")
        self.screen = pygame.display.set_mode((config.WINDOW_WIDTH, config.WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont("consolas", 16)
        self.small_font = pygame.font.SysFont("consolas", 12)
        self.hud = HUD(self.font, self.small_font)

        os.makedirs(config.HALL_OF_FAME_DIR, exist_ok=True)

        self.world = World()
        self.paused = False
        self.speed_multiplier = config.DEFAULT_SPEED_MULTIPLIER
        self.running = True

        self.banner_text = None
        self.banner_timer = 0.0
        self.attack_flashes = []  # list of [x1, y1, x2, y2, time_left]

        # self.agents/_dead_this_trial normally get populated by
        # _start_trial() before anything reads them. They're initialized
        # empty here as a defensive backstop for the parallel headless path
        # (_run_headless_trials_parallel), which -- unlike every other
        # path -- never calls _start_trial() at all (there's no single
        # "current trial's live world" once trials run concurrently across
        # processes), so a manual save (S key) or _end_generation's log line
        # landing before any sequential trial has ever run must not crash
        # trying to read attributes that were never set.
        self.agents = []
        self._dead_this_trial = []

        # --- fast-forward display state (see DISPLAY_EVERY_N_GENERATIONS in
        # config.py) ---
        self._generation_is_displayed = True
        self._speed_multiplier_before_display = None  # non-None while a forced display speed is active
        self._last_fastforward_draw_time = 0.0  # time.time() of the last periodic redraw/event-check
        # True for the entire synchronous duration of a generation-chain
        # (fast-forwarding through non-displayed generations, and/or running
        # a displayed generation's background trials 1..K-1) -- i.e. exactly
        # whenever we are NOT simply sitting at a normally-displayed
        # generation being driven frame-by-frame by run()'s own loop. Used
        # to guard against reentrancy: pressing R while this is True (e.g.
        # mid fast-forward) is ignored rather than nesting a second
        # generation-chain inside the first one, which would corrupt
        # whichever chain's in-progress trial/generation bookkeeping loses
        # the race -- see _handle_events and _start_new_run.
        self._chaining = False
        # True only for the specific duration of _run_headless_trials_parallel's
        # dispatch-and-wait loop -- narrower than self._chaining (which also
        # covers the ordinary sequential headless path, where self.agents
        # IS valid and a manual save is fine). Used by _save_best_agent to
        # know precisely when there's no "current trial" to snapshot.
        self._in_parallel_trials = False

        # --- headless-trial process pool (see HEADLESS_TRIAL_WORKERS in
        # config.py) -- created lazily on first use (see
        # _run_headless_trials_parallel) and reused across every
        # non-displayed generation for the life of the program, rather than
        # spun up/torn down per generation, since process creation is the
        # dominant fixed cost of multiprocessing on Windows (spawn-based,
        # no fork). Explicitly shut down in _shutdown (called from run()'s
        # finally, and from main() as a backstop) so worker processes never
        # outlive the main process. None of the objects passed into it are
        # ever pygame/display objects -- see _run_headless_trials_parallel. ---
        self._trial_pool = None

        self._start_new_run()

    # ------------------------------------------------------------------
    # Generation / run lifecycle
    # ------------------------------------------------------------------
    def _start_new_run(self):
        """(Re)start evolution from scratch with a brand-new random
        population. Guarded against reentrancy via self._chaining -- see
        that attribute's docstring in __init__ and _handle_events, which
        already avoids calling this while _chaining is True; this check is
        just a defense-in-depth backstop."""
        if self._chaining:
            return
        self.evolution = Evolution()
        genomes = [self.evolution.random_genome() for _ in range(config.POPULATION_SIZE)]
        self._speed_multiplier_before_display = None  # don't carry a stale saved-speed across a restart
        self._run_generations_until_displayed(genomes)

    # ------------------------------------------------------------------
    # Fast-forward display (see DISPLAY_EVERY_N_GENERATIONS in config.py)
    # ------------------------------------------------------------------
    def _is_display_generation(self, generation_index: int) -> bool:
        """True if this (0-indexed, same numbering as self.evolution.generation
        and the HUD's "Generation: N" line) generation should be rendered.
        Index 99 is the 100th generation and gets shown when
        DISPLAY_EVERY_N_GENERATIONS=100; generation 0 itself is NOT shown
        unless DISPLAY_EVERY_N_GENERATIONS==1, in which case every index
        satisfies this (identical to pre-feature behavior)."""
        return (generation_index + 1) % config.DISPLAY_EVERY_N_GENERATIONS == 0

    def _next_display_generation(self) -> int:
        """0-indexed generation number of the next generation that will be
        displayed, at or after the CURRENT one -- used by the fast-forward
        status screen (where the current generation is typically NOT itself
        displayed)."""
        n = config.DISPLAY_EVERY_N_GENERATIONS
        current_number = self.evolution.generation + 1  # 1-indexed count-so-far
        return -(-current_number // n) * n - 1  # ceil(current_number / n) * n - 1

    def _apply_display_speed_override(self, displayed: bool):
        """Forces DISPLAY_SPEED_MULTIPLIER while a DISPLAYED generation's
        rendered trial runs, regardless of the user's own +/- speed
        setting, then restores that setting once we move past it -- so the
        user's preference is never permanently overwritten. Deliberately a
        no-op when DISPLAY_EVERY_N_GENERATIONS <= 1: every generation is
        "displayed" in that case, and forcibly overriding speed every
        single generation would NOT be identical to pre-feature behavior
        (see requirement that N==1 must match old behavior exactly), so the
        override only activates once the feature is meaningfully
        distinguishing displayed from non-displayed generations."""
        if config.DISPLAY_EVERY_N_GENERATIONS <= 1:
            return
        if displayed:
            if self._speed_multiplier_before_display is None:
                self._speed_multiplier_before_display = self.speed_multiplier
            self.speed_multiplier = config.DISPLAY_SPEED_MULTIPLIER
        else:
            if self._speed_multiplier_before_display is not None:
                self.speed_multiplier = self._speed_multiplier_before_display
                self._speed_multiplier_before_display = None

    def _run_generations_until_displayed(self, genomes):
        """Flat loop (deliberately NOT recursive) that fast-forwards through
        any consecutive NON-displayed generations -- each run fully headless
        to completion, with fitness averaging / evolution / hall-of-fame
        saving all identical to the displayed path, only rendering skipped
        -- until it reaches a generation that SHOULD be displayed, at which
        point that generation's trial 0 is set up and control returns to the
        normal pygame run()/_update() loop to drive it in real time. Being a
        flat loop (not nested calls into itself for each generation) means
        DISPLAY_EVERY_N_GENERATIONS can be set arbitrarily large without the
        call stack growing with the number of generations skipped."""
        self._chaining = True
        try:
            while self.running:
                displayed = self._is_display_generation(self.evolution.generation)
                self._begin_generation(genomes, displayed)
                if not self.running:
                    return  # user quit mid fast-forward
                if displayed:
                    return  # trial 0 now runs in real time via run()'s own loop
                genomes = self._end_generation()
        finally:
            self._chaining = False
            self._reprime_clock()

    def _reprime_clock(self):
        """Discards however much real wall-clock time a just-finished
        synchronous chaining block (fast-forwarding through non-displayed
        generations, and/or a displayed generation's headless background
        trials) took to run.

        pygame.time.Clock.tick() measures elapsed time since its OWN last
        call, not since the last rendered frame -- it is never ticked while
        a chaining block runs. Without this, the very next tick() call made
        by run()'s loop would report that entire blocked duration as a
        single frame's dt, which instantly overshoots GENERATION_DURATION
        in one _update() call -- meaning a "displayed" generation would
        never actually render any real frames at all, it would time-warp
        through in one step and immediately chain into fast-forwarding the
        next non-displayed stretch. Calling tick() here (return value
        discarded) resets the clock's internal "last tick" timestamp to
        right now, so the next real tick() measures only genuine elapsed
        time going forward."""
        self.clock.tick(config.FPS)

    def _begin_generation(self, genomes, displayed: bool):
        """Set up a new generation's population for its first trial. For a
        DISPLAYED generation, only trial 0 is started here (_run_trial's
        render=True path just initializes state and returns immediately --
        the actual per-frame stepping happens via run()'s own loop calling
        _update()). For a NON-displayed generation, ALL
        FITNESS_TRIALS_PER_GENERATION trials run fully headless right here,
        since there's no rendered trial to hand off to the normal per-frame
        loop in that case. Genome identity is preserved across trials via
        Agent._genome_idx (set in _spawn_agent) so per-trial fitness values
        for the same genome can be collected and averaged correctly --
        unrelated to and unaffected by the display feature."""
        self._generation_genomes = genomes
        self._trial_fitness = {i: [] for i in range(len(genomes))}  # genome idx -> [fitness per trial]
        self._current_trial = 0
        # Survivor count of the LAST trial run for this generation, used only
        # for the end-of-generation log line (_end_generation) -- explicitly
        # tracked here (rather than reading len(self.agents) after the fact)
        # because the parallel headless path (_run_headless_trials_parallel)
        # never populates self.agents at all (there's no single "current
        # trial's live world" once trials run concurrently across
        # processes), so relying on self.agents would be wrong/stale for
        # that path. Both the sequential and parallel paths set this
        # explicitly at the point they actually know it.
        self._last_survivor_count = 0
        self._generation_is_displayed = displayed
        self._apply_display_speed_override(displayed)

        if displayed:
            self._run_trial(render=True)
        else:
            # Only a NON-displayed generation's trials are eligible for
            # process-pool parallelism and/or a coarser dt (see
            # HEADLESS_TRIAL_WORKERS / FAST_FORWARD_DT_MULTIPLIER in
            # config.py) -- a displayed generation's own background trials
            # (1..K-1, run from _advance_after_rendered_trial) are NEVER
            # touched by either: "only the non-displayed generations may be
            # sped up" applies to this branch alone.
            self._run_headless_generation_trials()

    def _run_headless_generation_trials(self):
        """Runs ALL of a non-displayed generation's FITNESS_TRIALS_PER_GENERATION
        trials, in parallel across worker processes when
        HEADLESS_TRIAL_WORKERS != 1 (the default), falling back to the
        original sequential in-process loop when it's exactly 1. Populates
        self._trial_fitness exactly as the sequential path always has --
        {genome_idx: [fitness_trial_0, fitness_trial_1, ...]} -- so
        _end_generation's averaging logic downstream is completely
        unaware of and unaffected by which path produced it."""
        if config.HEADLESS_TRIAL_WORKERS == 1:
            while self._current_trial < config.FITNESS_TRIALS_PER_GENERATION:
                if not self._run_trial(render=False):
                    return  # user quit
            return

        self._run_headless_trials_parallel()

    def _run_headless_trials_parallel(self):
        """Runs all of the current non-displayed generation's trials
        concurrently via ProcessPoolExecutor, using headless_trial.
        run_headless_trial -- a standalone function with zero pygame
        dependency (see that module's docstring) so nothing display-related
        is ever pickled into a worker process. Only plain picklable data
        (numpy weight arrays, color tuples, an int seed, a float dt) crosses
        the process boundary in either direction.

        Each trial gets its own independent, non-correlated random seed via
        secrets.randbits() -- cryptographically-sourced, not derived from
        time.time() or worker PID (both of which risk collisions/
        correlation if workers happen to start within the same clock tick)
        -- drawn here on the MAIN process before dispatch, so the set of
        seeds used is itself independent of how the OS schedules/spawns the
        worker processes.

        The event queue is still pumped periodically while trials run in
        the background (same ~0.2s status-screen cadence _run_trial uses)
        so the window stays responsive during a long parallel stretch, same
        as the original sequential fast-forward path.

        Retries once (with a freshly-recreated pool) if the pool breaks
        (concurrent.futures.process.BrokenProcessPool -- a worker process
        terminated abruptly; observed occasionally in some sandboxed/
        constrained environments even with correct, leak-free worker code,
        likely an OS/environment-level process limit rather than a bug in
        run_headless_trial). If the retry ALSO fails, falls back to the
        original sequential in-process loop for this generation rather than
        crash the whole evolutionary run over a transient worker death."""
        genomes = self._generation_genomes
        weights = [g.weights for g in genomes]
        colors = [g.color for g in genomes]
        dt = (1.0 / config.FPS) * config.FAST_FORWARD_DT_MULTIPLIER

        for attempt in range(2):
            if self._trial_pool is None:
                self._trial_pool = concurrent.futures.ProcessPoolExecutor(
                    max_workers=config.HEADLESS_TRIAL_WORKERS
                )

            futures = [
                self._trial_pool.submit(run_headless_trial, weights, colors, secrets.randbits(63), dt)
                for _ in range(config.FITNESS_TRIALS_PER_GENERATION)
            ]

            self._in_parallel_trials = True
            try:
                pending = set(futures)
                while pending:
                    pygame.event.pump()
                    now = time.time()
                    if now - self._last_fastforward_draw_time >= 0.2:
                        self._last_fastforward_draw_time = now
                        self._handle_events()
                        if not self.running:
                            for f in futures:
                                f.cancel()
                            return
                        if not self._generation_is_displayed:
                            self._render_fastforward_status()
                    done, pending = concurrent.futures.wait(pending, timeout=0.05)
            finally:
                self._in_parallel_trials = False

            try:
                survivor_counts = []
                for future in futures:
                    # (({genome_idx: fitness}, survivor_count)); .result()
                    # propagates any worker exception into the main process
                    # here, INCLUDING BrokenProcessPool -- caught below.
                    trial_result, survivor_count = future.result()
                    for genome_idx, fitness in trial_result.items():
                        self._trial_fitness[genome_idx].append(fitness)
                    survivor_counts.append(survivor_count)
            except concurrent.futures.process.BrokenProcessPool:
                print(f"[Parallel trials] Worker pool broke unexpectedly "
                      f"(attempt {attempt + 1}/2) -- recreating pool and retrying this generation's trials.")
                self._trial_pool = None  # discard the broken pool; next loop iteration creates a fresh one
                self._trial_fitness = {i: [] for i in range(len(genomes))}  # discard any partial results
                continue

            # No single "current world" exists once trials ran concurrently,
            # so there's no one true "the" survivor count the way the
            # sequential path has one -- min() across trials is reported
            # (the toughest of the K runs) as the most conservative/
            # informative single number for the end-of-generation log line
            # (see _end_generation).
            self._last_survivor_count = min(survivor_counts) if survivor_counts else 0
            self._current_trial = config.FITNESS_TRIALS_PER_GENERATION
            return

        # Both attempts broke -- fall back to the sequential in-process loop
        # for this generation rather than crash the run. Rare in practice;
        # worth a visible print since it means this generation ran slower
        # than the rest, which is useful to know if it happens repeatedly.
        print("[Parallel trials] Pool broke twice in a row -- falling back to sequential "
              "execution for this generation.")
        self._trial_fitness = {i: [] for i in range(len(genomes))}
        self._current_trial = 0
        while self._current_trial < config.FITNESS_TRIALS_PER_GENERATION:
            if not self._run_trial(render=False):
                return  # user quit

    def _advance_after_rendered_trial(self):
        """Called once a DISPLAYED generation's rendered trial 0 has just
        finished (from _update(), still inside run()'s normal per-frame
        loop). Runs any remaining trials (1..K-1) headless -- exactly like a
        non-displayed generation's trials, just starting from trial 1
        instead of 0 -- then ends the generation and fast-forwards through
        however many subsequent non-displayed generations follow, stopping
        once either the player quits or the next displayed generation is
        reached (at which point control returns here and, in turn, back to
        run()'s loop, which will drive ITS rendered trial 0 starting next
        frame)."""
        self._chaining = True
        try:
            while self._current_trial < config.FITNESS_TRIALS_PER_GENERATION:
                if not self._run_trial(render=False):
                    return  # player quit mid headless-trial
            genomes = self._end_generation()
        finally:
            self._chaining = False

        if not self.running:
            return
        self._run_generations_until_displayed(genomes)

    # ------------------------------------------------------------------
    # Trials
    # ------------------------------------------------------------------
    def _start_trial(self):
        """(Re)initialize world + agents for one trial of the current
        generation's population. Called once for the rendered trial (trial 0
        of a displayed generation) and once per headless trial otherwise --
        world.reset() reseeds food and _spawn_agent draws fresh random spawn
        coordinates each time, so no trial repeats the same environmental
        luck as another."""
        self.world.reset()
        self.agents = [self._spawn_agent(i, g) for i, g in enumerate(self._generation_genomes)]
        self.gen_time_elapsed = 0.0
        self.attack_flashes = []
        self._dead_this_trial = []  # (genome_idx, fitness) for agents that die mid-trial

    def _spawn_agent(self, genome_idx: int, genome: Genome) -> Agent:
        x = random.uniform(2, config.WORLD_WIDTH - 2)
        y = random.uniform(2, config.WORLD_HEIGHT - 2)
        brain = NeuralNetwork(config.N_INPUTS, config.HIDDEN_LAYER_SIZE, config.N_OUTPUTS, genome.weights)
        agent = Agent(x, y, genome.color, brain)
        agent._genome_idx = genome_idx  # ties this agent back to its genome across trials
        return agent

    def _run_trial(self, render: bool) -> bool:
        """Runs ONE trial of the current generation's population: fresh
        world/spawn layout (_start_trial), then simulate frame-by-frame
        until GENERATION_DURATION or the population is wiped out, then
        record this trial's fitness.

        render=True is used only for a displayed generation's very first
        trial. In that case this method does NOT loop itself -- it only
        calls _start_trial() and returns immediately -- because run()'s own
        per-frame loop must stay the single owner of real-time pacing,
        rendering, and event-handling (pause/speed/quit), exactly as before
        this feature existed. _update() (called by run() each real frame)
        drives the actual simulation via _step_simulation_frame and detects
        when this trial ends.

        render=False runs the WHOLE trial right here in a tight loop with
        no display.flip() and no clock.tick() throttling -- pure simulation
        speed -- used both for every trial of a non-displayed generation and
        for trials 1..K-1 of a displayed one. While it runs:
          - pygame.event.pump() is called every simulated frame (cheap) so
            Windows never flags the window "Not Responding".
          - roughly every 0.2s of real wall-clock time (time.time()-based,
            so it doesn't itself slow the simulation down), the event queue
            is fully processed (so QUIT/ESC during a long fast-forward
            stretch is honored promptly, not just between generations) and
            either the "Evaluating trial X/K..." banner (if this generation
            IS displayed -- the player is already watching it) or a
            lightweight "Fast-forwarding..." status screen (if it is NOT --
            see _render_fastforward_status) is redrawn, so the window
            visibly updates instead of looking stuck.

        Returns False if the player quit during this trial (self.running
        went False), True otherwise.
        """
        self._start_trial()
        if render:
            return True

        if self._generation_is_displayed:
            self.banner_text = (
                f"Evaluating trial {self._current_trial + 1}/{config.FITNESS_TRIALS_PER_GENERATION}..."
            )
            self.banner_timer = config.GENERATION_BANNER_DURATION
            self._render()  # one frame so the banner is actually visible before the fast loop below

        dt = 1.0 / config.FPS
        while self.gen_time_elapsed < config.GENERATION_DURATION and self.agents:
            pygame.event.pump()  # keep Windows from flagging the window "Not Responding"

            now = time.time()
            if now - self._last_fastforward_draw_time >= 0.2:
                self._last_fastforward_draw_time = now
                self._handle_events()
                if not self.running:
                    return False
                if not self._generation_is_displayed:
                    self._render_fastforward_status()

            self._step_simulation_frame(dt, render=False)

        self._record_trial_fitness()
        self._last_survivor_count = len(self.agents)
        self._current_trial += 1
        return True

    def _record_trial_fitness(self):
        """Stash this (now-finished) trial's per-genome fitness -- alive
        agents plus everyone who died mid-trial -- into self._trial_fitness,
        keyed by genome index so it can be averaged once all trials for this
        generation are done."""
        for agent in self.agents:
            self._trial_fitness[agent._genome_idx].append(agent.fitness())
        for idx, fitness in self._dead_this_trial:
            self._trial_fitness[idx].append(fitness)

    def _current_fitness_pool(self):
        """Live fitness values for everyone who has been part of the
        CURRENTLY RUNNING trial so far (currently alive + already dead this
        trial). Used only for the on-screen HUD snapshot of the rendered
        trial -- not what's fed to evolution (see _end_generation)."""
        values = [a.fitness() for a in self.agents]
        values.extend(f for _, f in self._dead_this_trial)
        return values

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        try:
            while self.running:
                raw_dt = self.clock.tick(config.FPS) / 1000.0
                self._handle_events()

                if not self.paused:
                    self._update(raw_dt * self.speed_multiplier)

                self._render()
        finally:
            self._shutdown()
            pygame.quit()

    def _shutdown(self):
        """Cleanly tears down the headless-trial worker pool, if one was
        ever created -- called from run()'s finally so this happens on
        every exit path (normal quit, exception, ESC/window-close), not
        just the happy path."""
        if self._trial_pool is not None:
            self._trial_pool.shutdown(wait=True, cancel_futures=True)
            self._trial_pool = None

    # ------------------------------------------------------------------
    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    if not self._chaining:
                        self._start_new_run()
                    # else: ignore -- a generation-chain (fast-forward
                    # and/or a displayed generation's background trials) is
                    # already synchronously in progress; reentering it here
                    # would corrupt whichever chain's in-progress
                    # trial/generation bookkeeping loses the race. R works
                    # again once a generation is normally on screen.
                elif event.key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.speed_multiplier = min(
                        config.MAX_SPEED_MULTIPLIER,
                        self.speed_multiplier + config.SPEED_MULTIPLIER_STEP,
                    )
                elif event.key in (pygame.K_DOWN, pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.speed_multiplier = max(
                        config.MIN_SPEED_MULTIPLIER,
                        self.speed_multiplier - config.SPEED_MULTIPLIER_STEP,
                    )
                elif event.key == pygame.K_s:
                    self._save_best_agent(manual=True)
                elif event.key == pygame.K_ESCAPE:
                    self.running = False

    # ------------------------------------------------------------------
    def _step_simulation_frame(self, dt, render: bool):
        """Advance the current trial's simulation by exactly one frame's
        worth of dt: world update, every living agent's act(), then
        remove/record any agent that died this frame. This is the one
        shared "what happens in a frame" implementation -- used both by
        _update() (a displayed generation's rendered trial, called once per
        real frame by run()) and by _run_trial()'s headless loop (every
        other trial) -- so there is a single copy of this logic rather than
        two near-duplicate copies.

        `render` controls whether attack_event visuals are recorded into
        self.attack_flashes: during headless fast-forward nothing is drawn
        per simulated frame, so tracking them would just waste memory/CPU
        for something invisible (matches pre-feature headless-trial
        behavior, which never populated attack_flashes either)."""
        self.gen_time_elapsed += dt
        self.world.update(dt)

        for agent in self.agents:
            agent.act(self.world, self.agents, dt)
            if render and agent.attack_event is not None:
                tx, ty = agent.attack_event
                self.attack_flashes.append([agent.x, agent.y, tx, ty, config.ATTACK_FLASH_DURATION])

        # Remove agents that died this frame, feeding the ecosystem where
        # they fell and stashing their final fitness for this trial.
        still_alive = []
        for agent in self.agents:
            if agent.alive:
                still_alive.append(agent)
            else:
                extra = int(agent.energy_collected / config.DEATH_BURST_ENERGY_DIVISOR)
                self.world.spawn_death_burst(agent.x, agent.y, extra_count=extra)
                self._dead_this_trial.append((agent._genome_idx, agent.fitness()))
        self.agents = still_alive

    def _update(self, dt):
        self._step_simulation_frame(dt, render=True)

        for flash in self.attack_flashes:
            flash[4] -= dt
        self.attack_flashes = [f for f in self.attack_flashes if f[4] > 0]

        if self.banner_timer > 0:
            self.banner_timer -= dt

        if self.gen_time_elapsed >= config.GENERATION_DURATION or not self.agents:
            self._record_trial_fitness()
            self._last_survivor_count = len(self.agents)
            self._current_trial += 1
            self._advance_after_rendered_trial()

    # ------------------------------------------------------------------
    def _end_generation(self):
        """Called once ALL FITNESS_TRIALS_PER_GENERATION trials for the
        current population have run. Each genome's fitness is its AVERAGE
        across those trials, not any single trial's (noisy) result -- see
        FITNESS_TRIALS_PER_GENERATION in config.py. With
        FITNESS_TRIALS_PER_GENERATION == 1 this is exactly the old
        single-trial value, so behavior is unchanged in that case.

        Returns the next generation's genomes list for the caller
        (_run_generations_until_displayed's loop, or
        _advance_after_rendered_trial) to continue with -- either normally
        evolved, or (in the rare "everyone died with nothing recorded"
        case) a fresh random population with self.evolution reset. This
        method never itself decides whether/how the next generation runs --
        that's the caller's job -- so it has exactly one exit path
        regardless of how many generations are being chained through
        fast-forward."""
        genomes_with_fitness = [
            (
                (sum(trials) / len(trials)) if (trials := self._trial_fitness[idx]) else 0.0,
                genome,
            )
            for idx, genome in enumerate(self._generation_genomes)
        ]

        if not genomes_with_fitness:
            # Everyone died with nothing recorded (shouldn't normally
            # happen) -- bail out safely with a fresh random population
            # rather than crash. Reset in place here rather than calling
            # _start_new_run() (which would try to re-enter
            # _run_generations_until_displayed -- exactly the nested-chain
            # hazard self._chaining exists to prevent if this bail-out ever
            # happens mid fast-forward) -- the caller's own loop just picks
            # up these fresh genomes and continues as if this had been a
            # normal generation transition.
            self.evolution = Evolution()
            return [self.evolution.random_genome() for _ in range(config.POPULATION_SIZE)]

        survivor_count = self._last_survivor_count
        gen_num = self.evolution.generation

        best_fitness, best_genome = max(genomes_with_fitness, key=lambda p: p[0])
        self._save_hall_of_fame(gen_num, best_fitness, best_genome)

        next_genomes, stats = self.evolution.next_generation(genomes_with_fitness)

        stagnation_note = (
            f"YES ({stats['fresh_injected']} fresh)" if stats["stagnation_triggered"] else "no"
        )
        print(
            f"[Gen {gen_num:4d}] best={stats['best_fitness']:.1f}  "
            f"avg={stats['avg_fitness']:.1f}  "
            f"diversity={stats['diversity']:.3f}  "
            f"mutation_boost={stats['mutation_boost']:.2f}x  "
            f"survivors={survivor_count}/{config.POPULATION_SIZE}  "
            f"stagnation_escape={stagnation_note}"
        )

        self.banner_text = f"Generation {gen_num} -> {gen_num + 1}"
        self.banner_timer = config.GENERATION_BANNER_DURATION

        return next_genomes

    # ------------------------------------------------------------------
    # Hall of fame
    # ------------------------------------------------------------------
    def _save_hall_of_fame(self, gen_num, fitness, genome: Genome, manual=False):
        prefix = "manual" if manual else "gen"
        fname = f"{prefix}_{gen_num}_fitness_{fitness:.1f}.npy"
        path = os.path.join(config.HALL_OF_FAME_DIR, fname)
        np.save(path, genome.weights)
        return path

    def _save_best_agent(self, manual=False):
        """Manual snapshot save (S key) -- reflects the CURRENTLY RUNNING
        trial only (a single playthrough), same as before this change; it's
        an instantaneous "what does the best agent look like right now" peek,
        not the multi-trial averaged fitness evolution actually selects on.

        Not meaningful during the parallel headless path
        (_run_headless_trials_parallel): trials run concurrently across
        processes there, so there's no single "currently running trial" on
        the main process to snapshot -- self.agents is just left over from
        whatever last ran sequentially (possibly nothing at all, at
        startup). Rather than silently save stale/empty data, this is a
        deliberate no-op with a message in that case."""
        if self._in_parallel_trials:
            print("[Manual Save] Skipped -- no single 'current trial' while fast-forwarding "
                  "in parallel; wait for the next displayed generation.")
            return
        pool = [(a.fitness(), Genome(a.brain.get_flat_weights(), a.color)) for a in self.agents]
        pool.extend((fitness, self._generation_genomes[idx]) for idx, fitness in self._dead_this_trial)
        if not pool:
            return
        best_fitness, best_genome = max(pool, key=lambda p: p[0])
        path = self._save_hall_of_fame(self.evolution.generation, best_fitness, best_genome, manual=True)
        print(f"[Manual Save] Saved current best (fitness={best_fitness:.1f}) -> {path}")

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _render(self):
        self.screen.fill(config.BACKGROUND_COLOR)
        pygame.draw.rect(self.screen, config.WALL_COLOR, self.screen.get_rect(), 2)

        for food in self.world.food:
            px, py = self._to_screen(food.x, food.y)
            r = max(2, int(food.radius * config.SCALE_X))
            pygame.draw.circle(self.screen, config.FOOD_COLOR, (px, py), r)

        for agent in self.agents:
            px, py = self._to_screen(agent.x, agent.y)
            r = max(3, int(config.AGENT_RADIUS * config.SCALE_X))
            pygame.draw.circle(self.screen, agent.color, (px, py), r)
            hx = px + int(math.cos(agent.heading) * r * 1.6)
            hy = py + int(math.sin(agent.heading) * r * 1.6)
            pygame.draw.line(self.screen, (255, 255, 255), (px, py), (hx, hy), 1)

        for x1, y1, x2, y2, t in self.attack_flashes:
            alpha = max(0.0, t / config.ATTACK_FLASH_DURATION)
            p1 = self._to_screen(x1, y1)
            p2 = self._to_screen(x2, y2)
            color = tuple(int(c * alpha) for c in config.ATTACK_FLASH_COLOR)
            pygame.draw.line(self.screen, color, p1, p2, 2)

        pool = self._current_fitness_pool()
        best_fitness = max(pool) if pool else 0.0
        avg_fitness = (sum(pool) / len(pool)) if pool else 0.0

        # HUD note explaining why THIS generation is visible while others
        # fly by -- only meaningful (and only shown) when the feature is
        # actually distinguishing displayed from non-displayed generations;
        # with DISPLAY_EVERY_N_GENERATIONS==1 every generation is displayed
        # and this stays absent, matching pre-feature behavior exactly.
        show_display_note = config.DISPLAY_EVERY_N_GENERATIONS > 1 and self._generation_is_displayed

        stats = {
            "generation": self.evolution.generation,
            "alive": len(self.agents),
            "best_fitness": best_fitness,
            "avg_fitness": avg_fitness,
            "generations_since_improvement": self.evolution.generations_since_improvement,
            "time_left": max(0.0, config.GENERATION_DURATION - self.gen_time_elapsed),
            "speed_multiplier": self.speed_multiplier,
            "paused": self.paused,
            "best_history": self.evolution.best_fitness_history,
            "avg_history": self.evolution.avg_fitness_history,
            "diversity": self.evolution.last_diversity,
            "mutation_boost": self.evolution.last_mutation_boost,
            "trial_num": self._current_trial + 1,
            "trials_total": config.FITNESS_TRIALS_PER_GENERATION,
            "is_display_generation": show_display_note,
            "next_display_generation": self.evolution.generation + config.DISPLAY_EVERY_N_GENERATIONS,
        }
        self.hud.draw(self.screen, stats)

        if self.banner_timer > 0 and self.banner_text:
            alpha = min(1.0, self.banner_timer / config.GENERATION_BANNER_DURATION)
            self.hud.draw_generation_banner(self.screen, self.banner_text, alpha)

        pygame.display.flip()

    def _render_fastforward_status(self):
        """Lightweight status screen drawn periodically (not every simulated
        frame -- see _run_trial's ~0.2s real-time throttle) while
        fast-forwarding through non-displayed generations, so the window
        visibly updates instead of looking stuck/frozen to Windows and the
        player can see roughly how far along the fast-forward stretch is."""
        self.screen.fill(config.BACKGROUND_COLOR)
        pygame.draw.rect(self.screen, config.WALL_COLOR, self.screen.get_rect(), 2)

        lines = [
            "Fast-forwarding...",
            "",
            f"Generation: {self.evolution.generation}",
            f"Trial: {self._current_trial + 1} / {config.FITNESS_TRIALS_PER_GENERATION}",
            f"Next display: generation {self._next_display_generation()}",
            "",
            "(ESC to quit)",
        ]
        line_height = 24
        y = config.WINDOW_HEIGHT // 2 - (len(lines) * line_height) // 2
        for line in lines:
            surf = self.font.render(line, True, (230, 230, 230))
            rect = surf.get_rect(center=(config.WINDOW_WIDTH // 2, y))
            self.screen.blit(surf, rect)
            y += line_height

        pygame.display.flip()

    def _to_screen(self, x, y):
        return int(x * config.SCALE_X), int(y * config.SCALE_Y)


def main():
    sim = Simulation()
    sim.run()


if __name__ == "__main__":
    main()

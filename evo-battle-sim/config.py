"""
Central configuration for the evolutionary battle simulation.

Every tunable knob lives here so behavior can be adjusted without touching
game logic elsewhere. Values are picked to give a reasonable starting
balance -- tweak freely.
"""

# ---------------------------------------------------------------------------
# Window / world geometry
# ---------------------------------------------------------------------------
WINDOW_WIDTH = 800                      # pixels
WINDOW_HEIGHT = 600                     # pixels
WORLD_WIDTH = 40                        # world units (x)
WORLD_HEIGHT = 30                       # world units (y)
SCALE_X = WINDOW_WIDTH / WORLD_WIDTH    # pixels per world unit (x)
SCALE_Y = WINDOW_HEIGHT / WORLD_HEIGHT  # pixels per world unit (y)

FPS = 60                                # target frames per second

# ---------------------------------------------------------------------------
# Population / generations
# ---------------------------------------------------------------------------
POPULATION_SIZE = 40             # number of agents alive per generation
# Was cut in half (25s -> 12.5s) earlier this project to reach more
# generations per minute of wall-clock time (combined with
# DEFAULT_SPEED_MULTIPLIER below (x2) that gave ~4x more generations observed
# per real-world minute overall, split 2x/2x rather than a straight 4x cut
# here -- see the "speed" tradeoff note for why).
#
# Restored 12.5 -> 25.0 (overnight session, Part 3 -- isolated single-variable
# change, no other mechanic touched). This session's own diagnosis repeatedly
# pointed at "most agents die well before GENERATION_DURATION, capping
# fitness at survival time rather than accumulated skill" as a real
# structural bottleneck (see e.g. START_ENERGY's history note below) -- more
# simulated time per generation gives skill differences more room to compound
# before that cutoff, which is the most directly-motivated single lever
# available, more so than e.g. world-size (which would shrink the existing
# perception-range-to-world-size ratio as a side effect, a second confound
# this change deliberately avoids). The wall-clock cost of the original 25s
# halving is no longer being paid for elsewhere the same way it was when this
# was first cut -- fast_train.py's parallel-trial harness (~8-10x speedup,
# independent of GENERATION_DURATION) affords paying it back here for a real
# game-design reason instead of a pure iteration-speed one.
GENERATION_DURATION = 25.0       # seconds of simulated time per generation
ELITISM_COUNT = 6                # top N agents copied unchanged into next gen
TOURNAMENT_SIZE = 4               # agents sampled per tournament-selection round

# --- multi-trial fitness averaging ---
# A single playthrough's fitness is dominated by environmental luck (spawn
# position, who happens to spawn nearby, whether food happens to be close by
# chance) -- not genome quality. Measured directly: re-running the SAME
# genome (weights untouched) 15 times, each time with a fresh spawn/food
# layout and the rest of the 40-agent population present, produced a fitness
# spread (~104.4) nearly as large as the ENTIRE GENERATION's fitness spread
# across 40 DIFFERENT genomes in a single evaluation (~196.3, ratio 0.84).
# Worse, the generation's nominal "best" genome (one single lucky run,
# fitness 215.1) averaged only 68.0 across 15 retests -- LOWER than the
# generation's nominal "worst" genome (fitness 18.8), which averaged 90.0.
# This single-sample noise is what was silently driving the permanent
# fitness plateau from ~gen 100 onward: rapid elite turnover, stagnation
# escape triggering like clockwork, and a flat avg curve coexisting with a
# wildly jumpy best curve -- none of it about actual genome quality.
# Each genome in the population is now evaluated this many times per
# generation (same population, fresh world/spawns each trial, competitive
# dynamics preserved) and evolution.next_generation() only ever sees the
# AVERAGE fitness across trials -- see Simulation._start_generation /
# _run_remaining_trials_headless / _end_generation in main.py.
# 1 == old single-trial behavior, fully backward compatible.
#
# Raised 3 -> 8 after measuring that 3 trials still left fitness-measurement
# noise nearly as large as the actual signal between genomes: a real gen-70
# population's noise/signal ratio was 0.85 at 3 trials (single-trial std
# ~142, averaged down to ~82 by 3 trials, vs a population signal std of
# ~96), and a genome ranked #1 by its 3-trial-averaged fitness dropped to
# rank 4/40 on a fresh independent retest (rank correlation only rho=0.275)
# -- selection (elitism + tournament) was picking "who got lucky spawns/
# combat this generation" nearly as much as "who is actually a better
# genome," which explains a fitness plateau appearing well before the
# population had converged on a good strategy. 8 (not a rounder 10) because
# this dev machine has 8 CPU cores and HEADLESS_TRIAL_WORKERS=None already
# parallelizes trials across a process pool -- at 3 trials only 3 of 8 cores
# were used concurrently, so 8 trials uses the full machine and should NOT
# cost ~2.67x the wall-clock time of 3 trials the way it would on a less-
# parallel setup (verified empirically, not assumed -- see the benchmark in
# the validation report this change shipped with).
FITNESS_TRIALS_PER_GENERATION = 8  # tunable -- ~Nx simulation time per generation (rendering unaffected)

# ---------------------------------------------------------------------------
# Genetic algorithm
# ---------------------------------------------------------------------------
MUTATION_RATE = 0.12             # base probability that any single weight gets mutated
MUTATION_MAGNITUDE = 0.35        # base stddev of gaussian noise added to a mutated weight

# --- interaction with NeuralNetwork.random_flat_weights' fan-in-aware W1
# initialization (see that function's docstring): DELIBERATELY left
# unchanged, not adjusted down to match W1's new smaller init scale
# (~1/sqrt(N_INPUTS) ~= 0.09 std). Checked via Monte Carlo before deciding:
# a single mutation event's noise (std=0.35) is ~4x larger than W1's entire
# init distribution, so W1 does NOT stay at its fan-in-scaled value --
# decay+mutation dynamics pull it back toward the same ~0.55 equilibrium
# documented above by roughly generation 30-50, regardless of starting
# scale (confirmed: same equilibrium reached whether starting from the old
# uniform(-1,1) init or the new fan-in-scaled init). This means the
# saturation fix is transient (strongest in early generations, fading by
# ~gen 30-50) rather than permanent at current settings -- reducing
# MUTATION_MAGNITUDE globally to protect W1 long-term was considered and
# rejected: W2/biases still init at the OLD uniform(-1,1) scale (std~0.58,
# no fan-in problem, since W2 only sums N_HIDDEN=20 terms not N_INPUTS) and
# would have their own mutation effectiveness crippled by a magnitude tuned
# for W1's much smaller scale. A proper permanent fix would need a
# per-weight-block mutation magnitude in evolution.py, which is a mutation-
# logic change and explicitly out of scope for this round -- left as a
# known follow-up rather than silently working around it here.


# --- adaptive mutation: automatically scales the two knobs above up when the
# population's genetic diversity (see evolution.population_diversity) drops,
# so exploration re-intensifies exactly when premature convergence threatens,
# instead of staying fixed at the same strength forever. ---
DIVERSITY_REFERENCE = 0.5          # RMS per-weight distance considered "healthy" (~0.82 = fully random population)
MUTATION_BOOST_MAX = 3.0           # multiplier applied to rate/magnitude at ~zero diversity
MUTATION_RATE_CEILING = 0.40       # adaptive rate will never exceed this
MUTATION_MAGNITUDE_CEILING = 0.80  # adaptive magnitude will never exceed this

# --- weight-magnitude control: fixes the unbounded drift measured in real
# runs (mean|weight| grew ~3.3x, max|weight| grew ~8x over 280 generations,
# correlation +0.994 with generation number -- gaussian mutation noise with
# no pull-back is a random walk that only ever grows). This plausibly
# explains the avg-fitness plateau after ~gen 100: as weights grow large
# relative to a fixed mutation magnitude, activations push toward
# tanh/sigmoid saturation and the same mutation step makes proportionally
# less behavioral difference, so exploration effectively weakens over time
# even though MUTATION_RATE/MAGNITUDE never changed.
#
# Two mechanisms, both applied only where offspring are actually produced
# (crossover + mutation, and stagnation-escape macro-mutants) -- NOT to
# elites, which must stay byte-identical copies of the actual best-scoring
# genome, and not to fresh-random genomes, which are already drawn from
# uniform(-1,1) and need no correction:
#   - WEIGHT_DECAY_RATE: every offspring's weights are pulled a small
#     fraction of the way back toward zero (multiplied by 1-rate) BEFORE
#     mutation noise is added. This is a continuous, gentle pull -- it
#     counteracts the random walk without erasing a weight's sign/identity
#     in one generation.
#   - WEIGHT_CLIP: a hard backstop clamp applied AFTER mutation noise, so
#     no single outlier weight can ever exceed this magnitude regardless of
#     how mutation-boosted the generation was.
#
# Values picked from a weight-space Monte Carlo using this project's real
# MUTATION_RATE/MUTATION_MAGNITUDE/ELITISM_COUNT (not guessed): decay=0.015
# alone settles mean|weight| at an equilibrium of ~0.55-0.56 under normal
# mutation strength -- close to a freshly-initialized population's scale
# (uniform(-1,1) has mean|w|~0.5), so this isn't over-shrinking weights
# toward uselessness, just stopping the one-directional drift. Under the
# worst case (MUTATION_MAGNITUDE_CEILING active every generation, which
# real runs never sustain continuously), decay alone still equilibrates
# around mean|w|~1.27 with occasional individual weights past 9 -- hence
# the WEIGHT_CLIP=5.0 backstop, which in that same worst-case scenario
# engages on under 0.2% of offspring weights and caps max|weight| exactly
# at 5.0 instead of letting it run away.
WEIGHT_DECAY_RATE = 0.015          # fraction pulled toward zero each generation (offspring only)
WEIGHT_CLIP = 5.0                  # hard clamp on any single weight's magnitude (offspring only)

# ---------------------------------------------------------------------------
# Niching / fitness sharing
# ---------------------------------------------------------------------------
# Without this, tournament selection collapses the whole population onto a
# single dominant strategy (whatever currently scores highest), because nothing
# rewards being *different*. Fitness sharing divides an individual's fitness
# (for selection purposes only -- not for logging/hall-of-fame) by how many
# genetically-similar neighbors it has, so crowded niches get discounted and
# distinct strategies can coexist instead of all converging to one optimum.
#
# SHARING_SIGMA was originally 0.4, based on a synthetic worst-case (a
# fabricated population of 33 genomes clustered ~0.02-0.03 RMS apart, meant
# to illustrate what happens once a population converges tightly). Measuring
# REAL populations from an actual training run (generations 80/100/109, 40
# genomes each) showed that worst-case doesn't actually occur here: the
# closest any two genomes ever got was ~0.36 RMS apart, and the typical
# nearest-neighbor distance was ~0.47-0.52. Elitism preserves the top-3
# *distinct* performers (not clones of one), and crossover+mutation never
# produce literal duplicates, so this GA doesn't naturally produce the tight
# cluster fitness sharing is meant to police. At the old 0.4, niche_count
# stayed at ~1.0 (i.e. sharing did essentially nothing) for two of the three
# snapshots and only mildly kicked in (max niche_count 1.10) at the latest one.
# 0.30 keeps sharing inert for this GA's *typical* real spread (confirmed: no
# rank inversions in real data at either value) while still closing the
# original synthetic worst-case if a population ever does converge that
# tightly -- that protection doesn't actually depend much on the exact sigma
# value, since 0.02-0.03 is far below any reasonable sigma either way.
# Going much tighter than this (e.g. 0.2) made sharing 100% inert (zero
# genomes diluted) against every real snapshot tested -- that's the "sigma so
# tight niching does nothing" failure mode.
#
# Raised 0.30 -> 0.45 after a real 80-generation run (both fitness-trial and
# fan-in-init fixes applied) showed the population's SKILL spread (across-
# genome std of true, noise-averaged-out fitness) collapsing from ~96 to ~42
# between an earlier and later generation, even though WEIGHT-space diversity
# stayed healthy the whole time (~0.47-0.56 mean pairwise RMS) -- i.e. the
# population was drifting into a crowd of genomes that are far apart in
# weight space but converging on similar realized SKILL, and 0.30 was
# provably inert against exactly that (mean niche_count=1.02, only 0.5% of
# pairs shared anything, confirmed by direct measurement on that real gen-79
# population). Checked the real pairwise-distance distribution before picking
# the new value (median=0.507, nearest-neighbor median=0.357,
# nearest-neighbor p75=0.401): 0.45 sits just above the nearest-neighbor
# spread, so it engages specifically on genomes crowded near at least one
# neighbor (mean niche_count=1.77, meaningfully non-inert) without dragging
# in every pair at the population's typical general spacing the way 0.50+
# would (mean niche_count 2.9-4.9, 88-93% of the population diluted). Also
# checked for the failure mode the ORIGINAL 0.4->0.3 change was explicitly
# guarding against (rank inversions): sharing at 0.45 does let some
# lower-raw-fitness genomes outrank higher-raw-fitness ones in the shared
# pool by a wide margin (up to ~200 fitness points) -- but this is fitness
# sharing working as designed (Goldberg & Richardson), not a bug, and
# next_generation()'s elitism copies ranked[:ELITISM_COUNT] using RAW fitness
# directly, never the shared pool -- so the actual best-known genomes are
# ALWAYS preserved unchanged regardless of how sigma is set here. Only the
# remaining ~85% of the population (filled via tournament selection +
# crossover, which DOES use the shared pool) is affected, which is exactly
# the mechanism meant to keep the breeding gene pool broad instead of letting
# it crowd around whatever currently scores highest.
SHARING_SIGMA = 0.45             # RMS per-weight distance within which two genomes count as "same niche"
SHARING_ALPHA = 1.0              # sharing kernel falloff exponent (1.0 = linear falloff)

# ---------------------------------------------------------------------------
# Stagnation escape
# ---------------------------------------------------------------------------
STAGNATION_GENERATIONS = 8       # gens without a new best-ever fitness before we inject fresh blood
FRESH_BLOOD_FRACTION = 0.15      # fraction of population replaced when triggered
FRESH_BLOOD_RANDOM_SHARE = 0.5   # of that fraction, how much is pure-random vs. macro-mutated elites

# ---------------------------------------------------------------------------
# SCORING / REWARD WEIGHTS -- tune these to change what evolution optimizes for
# ---------------------------------------------------------------------------
# This is the COMPLETE fitness formula (see agent.Agent.fitness) -- every
# agent's score each generation is exactly:
#
#   fitness = FITNESS_WEIGHT_ENERGY   * energy_collected   (total energy gained from food, lifetime)
#           + FITNESS_WEIGHT_SURVIVAL * survival_time      (seconds alive this generation)
#           + FITNESS_WEIGHT_KILLS    * kills               (count of enemies finished off)
#           + FITNESS_WEIGHT_DAMAGE_DEALT * damage_dealt   (total damage points landed, kill or not)
#
# There is no separate direct penalty term in this formula -- nothing is ever
# subtracted from fitness itself. "Penalties" all work indirectly, by costing
# ENERGY (see agent.Agent.act), which can end a generation early and cap how
# much of the four terms above an agent gets to accumulate:
#   - BASE_METABOLISM, MOVE_ENERGY_COST: passive/movement upkeep (config below)
#   - ATTACK_COST: energy spent on a landed attack
#   - ATTACK_WHIFF_COST (in the "Agent physiology" section below): energy lost
#     signalling "attack" with no enemy in range -- the one true penalty knob,
#     raise it to punish reflexive/trigger-happy attacking harder, lower it
#     (even to 0.0) to make aggression free again.
#
# Rebalancing guide: raise FITNESS_WEIGHT_SURVIVAL and/or lower
# FITNESS_WEIGHT_KILLS/DAMAGE_DEALT to push evolution toward passive,
# evasive strategies; do the opposite to push toward aggression. Raise
# FITNESS_WEIGHT_ENERGY to emphasize foraging skill specifically. All four
# are read fresh every time fitness() is called, so changes take effect on
# the very next run (no other code needs to change).
FITNESS_WEIGHT_ENERGY = 1.0      # weight per unit of energy collected from food
FITNESS_WEIGHT_SURVIVAL = 2.0    # weight per second survived
FITNESS_WEIGHT_KILLS = 1.0       # weight per successful kill (was 40.0 -- see config.py
                                  # history/commit notes for the rebalance rationale:
                                  # at 1.0, a kill itself is worth less than 1/9th of a
                                  # single landed hit's own FITNESS_WEIGHT_DAMAGE_DEALT
                                  # credit, and ~1/25th of surviving a full generation,
                                  # so "finishing" an opponent is no longer separately
                                  # incentivized beyond the damage already dealt getting there)
# Partial credit per point of damage dealt (even without a kill). Previously
# attacking only paid off on the finishing blow, so there was zero fitness
# gradient reinforcing "getting better at fighting" -- it was all-or-nothing.
# This smooths that into a gradient the GA can actually climb.
FITNESS_WEIGHT_DAMAGE_DEALT = 0.5
# Flat bonus for surviving the ENTIRE generation duration without dying (i.e.
# still alive when time runs out, as opposed to just accumulating survival
# time up to the moment of death). FITNESS_WEIGHT_SURVIVAL already rewards
# every second alive continuously; this is an additional discrete reward
# specifically for "made it to the end," on top of that. See agent.Agent.fitness
# for how "survived the full duration" is detected (via self.age, not a
# generation-loop flag, so this works identically whether the caller is the
# real game loop or a headless test harness).
FITNESS_BONUS_FULL_SURVIVAL = 5.0

# ---------------------------------------------------------------------------
# Agent perception (raycasting)
# ---------------------------------------------------------------------------
# NUM_RAYS deliberately left at 8, NOT increased. Diagnostics showed thin
# zero-width rays miss nearby small objects most of the time (food at
# distance 3 was invisible 74% of the time) -- but doubling ray count only
# reduces that miss rate, it can never guarantee detection, and it roughly
# doubles the network's input/weight count on top of the guaranteed-detection
# supplement below. Since NEAREST_OBJECT_INPUTS (below) already gives 100%
# reliable nearest-food/nearest-enemy detection, the rays' remaining job is
# coarse spatial awareness (walls, general layout, multiple objects) -- 8 is
# still adequate for that coarser purpose, so we keep input growth modest.
NUM_RAYS = 8                     # rays cast per agent, evenly spread around its heading
RAY_MAX_DISTANCE = 7.0           # world units a ray can "see" (kept modest for perf + realism)
# Each ray reports (normalized distance, is_wall, is_food, is_rare_food,
# is_enemy) -- a one-hot encoding of hit type instead of a single ordinal
# float (which would falsely imply an order between categories that have
# none). "no hit" is implied by all one-hot bits being 0, so we don't need
# an extra bit for it. is_rare_food added alongside is_food (second food
# type, see RARE_FOOD_* below) -- mirrors exactly how is_food/is_enemy
# already work, same pattern, one more category.
RAY_VALUES_PER_RAY = 5

# Guaranteed-detection supplement, independent of ray geometry: the nearest
# food, nearest rare food, and nearest enemy within RAY_MAX_DISTANCE, found
# by direct distance comparison (not raycasting), so they can never be
# "missed" just because they fall between two ray lines. Includes the
# enemy's energy so agents can make a risk-aware attack-or-flee decision
# instead of attacking blindly.
#   nearest_food:      (distance_norm, sin(relative_angle), cos(relative_angle))
#   nearest_rare_food:  (distance_norm, sin(relative_angle), cos(relative_angle))
#   nearest_enemy:      (distance_norm, sin(relative_angle), cos(relative_angle), enemy_energy_norm)
# Angles are encoded as sin/cos (not a raw angle) to avoid the -pi/+pi wrap
# discontinuity, and are relative to the agent's own heading to stay in the
# same egocentric frame the ray inputs already use. nearest_rare_food slots
# in right after nearest_food, same 3-value shape (rare food doesn't carry
# an "energy" analog the way an enemy does, so no 4th value needed).
N_SUPPLEMENT_INPUTS = 10

# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------
HIDDEN_LAYER_SIZE = 20           # neurons in the single hidden layer (was 14; a bit
                                  # more representational headroom for multi-modal
                                  # strategies, still small enough for pop=40 to search)
N_STATIC_INPUTS = 3              # own energy (normalized) + own age (normalized) + own
                                  # boost_charge (normalized, see INVEST_* below, overnight
                                  # session Part 2) -- was 2, +1 for the new investment
                                  # mechanic's state, so the network can perceive "how
                                  # charged is my boost already" instead of investing blind.
# Input count is DERIVED from the above, never hardcoded, so changing
# NUM_RAYS/RAY_VALUES_PER_RAY/N_SUPPLEMENT_INPUTS/N_STATIC_INPUTS automatically
# resizes the network correctly -- including NeuralNetwork.random_flat_weights'
# fan-in-aware W1 scaling (1/sqrt(N_INPUTS)), which reads N_INPUTS fresh at
# genome-creation time, so the new boost_charge input's W1 row gets the SAME
# scaled init as every other input's row automatically, no special-casing
# needed (see that function's docstring in neural_network.py).
N_INPUTS = N_STATIC_INPUTS + NUM_RAYS * RAY_VALUES_PER_RAY + N_SUPPLEMENT_INPUTS
N_OUTPUTS = 4                     # dx (tanh), dy (tanh), attack (sigmoid), invest (sigmoid --
                                  # overnight session Part 2, see INVEST_* below. Same
                                  # activation pattern as attack: sigmoid 0..1, thresholded/
                                  # scaled in Agent.act, not here.) W2's fan-in is
                                  # HIDDEN_LAYER_SIZE regardless of N_OUTPUTS (each output
                                  # neuron sums over the SAME 20 hidden units independent of
                                  # how many sibling outputs exist), so the new output's W2
                                  # column needs no fan-in adjustment either -- it gets the
                                  # same untouched uniform(-1,1) init every other W2 column
                                  # (including the existing attack column) already uses.

# ---------------------------------------------------------------------------
# Agent physiology
# ---------------------------------------------------------------------------
AGENT_RADIUS = 0.5                # world units; used for rendering + collisions
# Raised 60.0 -> 90.0 / 150.0 -> 200.0 (open-ended exploration, post
# food-zones attempts, after ATTACK_DAMAGE reduction was tried and reverted
# -- see that entry below for why). Root problem being targeted: three
# consecutive 150-generation runs (zones-only, zones+predation-bursts,
# zones+predation-bursts+lower-attack-damage) all plateaued, and all three
# showed survivor counts collapsing from ~10-11/40 at gen 0-10 down to a
# persistent 3-9/40 for the rest of the run -- most of the population dies
# well before GENERATION_DURATION every single generation, capping most
# agents' fitness at roughly "how long until I ran out of energy" rather
# than accumulated skill. Lowering ATTACK_DAMAGE (tried first) didn't fix
# this -- likely because both combatants still pay ATTACK_COST on every
# attempt, so a longer fight just means more total attack-cost energy
# burned by both sides, not necessarily more survival time -- so trying a
# more direct lever instead: a bigger energy buffer gives every agent (not
# just ones who avoid combat) more room to recover from mistakes/bad luck
# before dying, real skill differences (foraging efficiency, positioning,
# when to fight vs flee) more time to actually compound into different
# fitness outcomes across a generation, regardless of the exact combat math.
START_ENERGY = 90.0                # energy a newly spawned agent starts with
MAX_ENERGY = 200.0                 # energy is clamped to this ceiling
BASE_METABOLISM = 1.2             # energy/sec drained just for being alive (idling is cheap, not free)
MOVE_SPEED = 6.0                  # world units/sec at full throttle (|dx,dy| output magnitude = 1)
MOVE_ENERGY_COST = 0.9            # energy per (unit-speed * second) of movement -- makes speed costly

# Tried an energy-based compounding speed bonus here (agents that foraged
# well move faster, letting them reach more food) -- REVERTED: a real
# 150-generation run showed the skill-signal std collapse to 23.62 (worse
# than the ~42-44 baseline, and the worst of every attempt this session)
# while the fitness ceiling stayed essentially unchanged (~134-135, same as
# without the bonus). The mechanism amplified within-trial LUCK (an early
# food find compounding into more speed, more food, more lead) rather than
# genuine genome quality, which is exactly the failure mode it was supposed
# to guard against -- a steeper-looking early climb with less real skill
# differentiation underneath, not a genuine improvement. MOVE_SPEED is
# applied plain in Agent.act again, no multiplier.

ATTACK_RANGE = 1.4                # world units within which an attack can land
# Tried lowering 18.0 -> 12.0 first (open-ended exploration, post
# food-zones attempts) to extend how many hits a kill takes, on the theory
# that survivor counts collapsing to 3-9/40 (see START_ENERGY above) was
# capping how much time skill differences had to compound into fitness
# differences. REVERTED: a full 150-generation run at 12.0 didn't raise
# survivor counts at all (still 3-9/40) and ended LOWER than either prior
# attempt (avg 170.7 vs 187.1/186.1) -- likely because ATTACK_COST is paid
# by both combatants on every attempt regardless of damage-per-hit, so a
# longer fight just burns more total attack-cost energy rather than
# extending survival. Back to the original value; trying the more direct
# START_ENERGY/MAX_ENERGY increase above instead.
ATTACK_DAMAGE = 18.0              # energy drained from the victim per successful hit
ATTACK_COST = 4.0                 # energy spent by the attacker per attempted hit (so attacking isn't free)
ATTACK_COOLDOWN = 0.4             # seconds between attacks by the same agent
# The one direct "penalty" knob for reward-shaping purposes -- see the
# SCORING / REWARD WEIGHTS section above for how this fits into the full
# picture of what evolution is optimizing for.
# Cost for signalling "attack" while no enemy is in range (a "whiff"). Previously
# this was completely free, so evolution had zero pressure to make the attack
# decision context-sensitive -- diagnostics showed the best trained agent from a
# real run attacked ~80% of the time with 0% chance an enemy was even visible.
# Set to less than ATTACK_COST (a whiff is a smaller mistake than a committed
# attack that doesn't finish the target -- no energy/damage is exchanged) but
# clearly non-zero: gated by the same ATTACK_COOLDOWN as a real attack (so it
# can't be charged more than 2.5x/sec), a constant blind-attacker would lose
# up to ~46 energy per generation to whiffing alone -- comparable to a third of
# MAX_ENERGY, enough to meaningfully select against reflexive spamming without
# making a single justified-but-missed attack fatal.
ATTACK_WHIFF_COST = 1.5

# --- currency/investment mechanic (overnight session, Part 2) -- the network
# itself decides whether/how much to invest, via the 4th output neuron
# (invest_signal, sigmoid 0..1, see N_OUTPUTS above), unlike the REVERTED
# Attempt 6 mechanic (see the "energy-based compounding speed bonus" note
# above START_ENERGY), which converted energy_collected into a speed
# multiplier AUTOMATICALLY and IDENTICALLY for every agent -- no real choice,
# just luck amplification (an early food find compounding into more speed,
# more food, more lead), which collapsed skill-signal std to 23.62. This
# version requires a genuine per-frame decision AND spends a resource that's
# needed elsewhere, so it can't just be free luck-amplification the same way.
#
# Banked-points source: an agent's "banked points" are simply its CURRENT
# ENERGY balance -- the only resource it already has that's spendable,
# bounded, and continuously earned/depleted by its own actions, so no new
# parallel currency needs to be introduced or explained. Investing literally
# means diverting some currently-held energy into boost_charge (a new,
# separate, decaying meter -- see Agent.__init__/Agent.act) instead of
# leaving it available for metabolism/movement/attacks.
#
# What investing buys: a capped, TEMPORARY speed multiplier (chose speed,
# not perception or attack, specifically so this is a clean apples-to-apples
# comparison against Attempt 6's speed mechanic -- same target stat, only
# "automatic" vs. "chosen and costly" differs, isolating exactly the
# variable Part 2 exists to test). boost_charge decays continuously
# (BOOST_DECAY_RATE) regardless of whether the agent keeps investing, so a
# single early investment does NOT coast for the rest of a 12.5s trial --
# sustaining any speed benefit requires ongoing re-investment, i.e. an
# ongoing energy tax, not a one-time cost.
#
# Real, legible downsides (required so "always invest everything" isn't
# trivially optimal -- verified empirically below, not just asserted):
#   1. Invested energy is subtracted from self.energy immediately and can
#      never be un-invested -- it does NOT count toward energy_collected
#      (the fitness-tracked lifetime food total), so it's pure spend, no
#      direct fitness credit, only an indirect bet that resulting speed pays
#      off in MORE future foraging/combat/survival than it cost.
#   2. If the agent dies while holding boost_charge > 0, that energy is
#      simply gone -- contributed nothing, "wasted on death" exactly as
#      required.
#   3. Boosted movement itself costs proportionally MORE energy (Agent.act
#      scales the existing MOVE_ENERGY_COST by the same speed_multiplier),
#      not just the investment itself -- a double energy cost (paying to
#      charge the boost, then paying more to use it) that must be
#      outweighed by the resulting fitness gain to be worthwhile.
#   4. Energy is the same finite pool BASE_METABOLISM/ATTACK_COST draw from
#      -- over-investing risks starving to death early, losing all further
#      FITNESS_WEIGHT_SURVIVAL/FITNESS_WEIGHT_ENERGY accumulation for the
#      rest of the trial.
#
# Physics-safety check (same style as Attempt 6's speed cap, see
# FAST_FORWARD_DT_MULTIPLIER's collision-margin analysis above): at full
# boost (multiplier applied to MOVE_SPEED=6.0), max per-step movement in a
# headless generation (dt=(1/60)*FAST_FORWARD_DT_MULTIPLIER=1/30s) is
# 6.0*BOOST_MAX_SPEED_MULTIPLIER/30. At 1.25x that's 0.25 world units/step --
# 83% of FOOD_RADIUS (0.3) but only 31% of the actual eating-check radius
# (AGENT_RADIUS+FOOD_RADIUS=0.8) and 18% of ATTACK_RANGE (1.4), so no
# tunneling risk (consistent with the existing margin analysis, which
# flagged 3.0x+ dt multipliers, not this speed multiplier, as the danger
# zone). Displayed (non-fast-forward) generations use dt=1/60 and are even
# safer (0.125 units/step).
INVEST_MAX_RATE_PER_SEC = 6.0       # max energy/sec divertible into boost_charge at invest_signal=1.0
                                     # (~5x BASE_METABOLISM -- meaningfully costly if sustained)
BOOST_CHARGE_CAP = 12.0             # max boost_charge meter value (energy-units) -- ~2s of
                                     # continuous full investment to fill from empty, ignoring decay
BOOST_DECAY_RATE = 0.4              # fraction of current boost_charge lost per second (continuous) --
                                     # time-constant ~2.5s, so a charge fades meaningfully within a
                                     # 12.5s trial and must be actively resustained, not "set and forget"
BOOST_MAX_SPEED_MULTIPLIER = 1.25   # speed multiplier at FULL boost_charge (see physics-safety check above)

# ---------------------------------------------------------------------------
# Food / world ecosystem
# ---------------------------------------------------------------------------
FOOD_RADIUS = 0.3
FOOD_ENERGY_VALUE = 22.0          # energy gained by eating one food item
MAX_FOOD = 160                    # ecosystem-wide food cap
FOOD_SPAWN_RATE = 6.0             # new food items per second (subject to MAX_FOOD)
DEATH_FOOD_BURST_COUNT = 4        # food items scattered when an agent dies
GRID_CELL_SIZE = 4.0              # spatial-hash cell size (world units) used for food queries

# --- spatial food-density zones ("moderate complexity" redesign, step 1) ---
# Senior-design review this session found the plateau's real cause wasn't
# selection/measurement (three independent fixes -- more fitness trials,
# fan-in-aware NN init, and a proper statistically-confirmed niching re-test
# across 3 seeds each at SHARING_SIGMA 0.30 vs 0.45 -- all worked as
# designed on their own narrow mechanism but left the across-genome
# true-fitness ("skill signal") std collapsed at ~42, essentially identical
# whether niching was inert or actively engaged). Meanwhile weight-space
# diversity stayed healthy (~0.50 RMS distance) the whole time -- i.e.
# genuinely different genomes kept converging on the same OUTCOME, because
# the environment only ever offered one real "job" (forage-and/or-fight in
# a uniform, featureless arena). This is the first of the 3 proposed
# high-impact/low-complexity fixes for that -- split the world into
# equal-width vertical zones with different food-spawn densities, so a
# "safe/poor" forager and a "risky/rich" forager can both be independently
# viable strategies instead of one dominant strategy with variable
# execution quality. Deliberately NOT combined with the other 2 proposed
# mechanics (second food type, death-burst scaling) this pass -- one
# variable at a time, per this project's established diagnostic practice.
#
# Values are RELATIVE weights, not absolute rates -- World normalizes them
# automatically (see World.__init__) so the TOTAL spawn rate and TOTAL
# standing-food cap across all zones together exactly match FOOD_SPAWN_RATE/
# MAX_FOOD above, unchanged from the old uniform baseline. Only WHERE food
# spawns differs, not how much exists overall -- this isolates "does
# spatial variation create specialization" from "did the world just get
# richer/poorer," matching how every other change in this project has been
# isolated (one variable, measured against the existing baseline).
#
# 3 zones (not 2): a "poor" and "rich" end plus a "normal" middle band at
# the exact old uniform rate, so there's an internal within-run reference
# for what pre-change behavior looked like, and 3 independently viable
# options (low-risk/low-reward, baseline, high-risk/high-reward) instead of
# just 2. "Risk" in the rich zone is emergent, not a new mechanic: more
# food draws more agents into the same area, which raises encounter/combat
# rate there purely through existing attack mechanics -- no new risk logic
# needed. Left-to-right (increasing x): poor, normal, rich.
#
# Deliberately does NOT touch Agent, NeuralNetwork, or N_INPUTS -- agents
# already perceive food spatially via the existing ray one-hot-food-hit
# channels and the guaranteed-nearest-food supplement (see agent.perceive),
# so a zone's higher/lower density is something an agent can already sense
# and react to without any new input.
#
# Softened from [0.3, 1.0, 1.7] (open-ended exploration, post senior-design
# review): a real 150-generation continuous run at the original ratio
# plateaued again (avg fitness oscillating 177-192 from generation ~50
# onward, no net growth gen 50->150), and a qualitative trajectory check on
# that run's population showed why -- 82.5% of agents (33/40) converged on
# the rich zone as their dominant location, with the poor zone acting as
# closer to a death trap than a real alternative strategy (several
# poor-dominant agents died within 26-103 frames, vs 500-750 for
# rich-dwellers). At the original 5.67x rich:poor density ratio, "poor" just
# wasn't survivable enough to be a genuine second niche. 2.33x keeps a real
# contrast (rich still meaningfully better) while giving poor/normal a
# fighting chance to be actually viable long-term strategies instead of a
# strategy nobody can actually live on.
FOOD_ZONE_MULTIPLIERS = [0.6, 1.0, 1.4]  # poor, normal, rich (relative -- auto-normalized)

# --- predation incentive: death-food-bursts scaled by the victim's lifetime
# foraging success (open-ended exploration, alongside the zone softening
# above -- tried together per explicit permission to not isolate variables
# during this phase). Previously a kill was worth the exact same food
# regardless of who was killed -- no incentive to be selective about WHO to
# fight, which left "hunt the well-fed" as a strategy with zero fitness
# signal behind it even though it's an obviously sensible real strategy.
# Scales by agent.energy_collected (total food eaten over the victim's
# lifetime, already tracked for fitness -- not remaining energy, which is
# always ~0 at the moment of death) so a well-fed forager is a genuinely
# more valuable kill than a starving one. Capped so one very successful
# victim can't flood the local area with food.
DEATH_BURST_ENERGY_DIVISOR = 50.0  # extra death-burst items = energy_collected / this
DEATH_BURST_EXTRA_MAX = 8          # cap on the bonus items from a single kill

# --- second food type: RARE_FOOD (senior-design-review follow-up, targeted
# at the plateau's diagnosed root cause -- one real strategic "job" -- more
# directly than the reverted compounding-speed attempt was). Worth much
# more per item than regular food, but far rarer -- a genuine forager's
# prey-choice trade-off (chase a rare big payoff at real search-time/energy
# cost, or stick to reliable small ones?), not just free extra energy.
# Independently motivated by the compounding-speed attempt's own finding: a
# genuine pure-forager top-15 genome appeared for the first time across 6
# attempts (0 damage, 198 energy, survived the full trial) -- foraging-as-
# a-second-job was close to viable but didn't have enough texture of its
# own to stabilize into a real niche. A second, distinctly-perceivable
# resource is a more targeted way to give it that texture than a global
# speed multiplier was.
#
# Deliberately spawns UNIFORMLY across the whole world (same
# _spawn_random_food(zone_idx=None) helper the death-burst food already
# uses), NOT zone-weighted -- keeps this decoupled from the existing
# poor/normal/"rich" DENSITY zones (a separate, already-shipped mechanic;
# note the naming collision with "rich" is deliberately avoided by calling
# this RARE_FOOD, not "rich food," even though earlier discussion used that
# as an example name) so rare food's own effect can be measured and
# explained on its own terms: its risk is pure scarcity, not zone-crowding
# risk, which keeps the two mechanics' effects separable rather than
# confounded.
RARE_FOOD_ENERGY_VALUE = 66.0    # 3x FOOD_ENERGY_VALUE (22.0) -- meaningfully worth detouring for
# Doubled SPAWN_RATE 0.5->1.0 and MAX_RARE_FOOD 12->24 TOGETHER, not just
# the cap alone (single-variable tuning pass, discoverability only --
# RARE_FOOD_ENERGY_VALUE deliberately untouched). Reasoning for doubling
# both: reset() seeds each trial at HALF the cap (see World.reset), and at
# the old rate+cap, a trial's rare food count grew from 6 (seed) to
# 6+0.5*12.5=12.25 -> capped at 12 -- i.e. it only just reached its cap by
# the very end of a 12.5s trial, meaning for MOST of any given trial there
# was actually LESS rare food standing than the nominal cap implied.
# Raising the cap alone (without the rate) would make that gap WORSE (take
# even longer to fill); raising the rate alone (without the cap) wouldn't
# raise the ceiling at all. Doubling both together preserves the same
# fill-by-end-of-trial timing shape, just at 2x the standing density
# throughout -- a cleaner "make it more discoverable" change than either
# half alone. Still clearly scarcer than regular food (6x by rate, 6.67x by
# cap, vs the old 12x/13.3x) -- halved, not eliminated, so the risk/reward
# trade-off stays real per the task's explicit requirement.
RARE_FOOD_SPAWN_RATE = 1.0       # items/sec -- ~6x rarer than regular FOOD_SPAWN_RATE (6.0)
MAX_RARE_FOOD = 24               # ecosystem-wide cap (regular MAX_FOOD=160) -- ~6.67x rarer

# --- rare-food perception range (overnight session, Task 1) -- separate,
# much larger detection range for the GUARANTEED nearest-rare-food
# supplement only (Agent.perceive), NOT for the rays or nearest_food/
# nearest_enemy, which stay at RAY_MAX_DISTANCE. Motivated by attempt 8:
# doubling spawn rate raised engagement (17.5%->30% of the population ate
# rare food) but did NOT raise skill-signal std (28.98->25.92) -- getting
# one was still mostly "did I happen to start near it," not skill. Letting
# agents sense a rare item from much farther away gives them real TIME
# budget to deliberately navigate toward it (MOVE_SPEED=6.0 units/sec *
# GENERATION_DURATION=12.5s = 75 max theoretical travel distance, so a
# detection at range 20 leaves ample time to actually get there) -- this
# tests whether the bottleneck really is "can't find it in time" (skill-
# limited, and this should help) vs. something else. 20.0 is ~2.86x
# RAY_MAX_DISTANCE and ~40% of the world's diagonal (50.0) -- meaningful
# extended awareness, not full-map omniscience (some far rare food remains
# genuinely undetectable, preserving real scarcity/uncertainty).
RARE_FOOD_PERCEPTION_RANGE = 20.0
# ---------------------------------------------------------------------------
COLOR_JITTER = 12                 # max +/- RGB jitter applied to a child's inherited color
BACKGROUND_COLOR = (18, 18, 24)
FOOD_COLOR = (60, 200, 90)
WALL_COLOR = (70, 70, 90)
ATTACK_FLASH_COLOR = (255, 60, 60)
ATTACK_FLASH_DURATION = 0.15      # seconds the attack line effect is visible

# ---------------------------------------------------------------------------
# Simulation speed control
# ---------------------------------------------------------------------------
MIN_SPEED_MULTIPLIER = 0.25
MAX_SPEED_MULTIPLIER = 6.0
SPEED_MULTIPLIER_STEP = 0.25
DEFAULT_SPEED_MULTIPLIER = 6.0   # was 2.0; a further 3x on top of the previous 4x
                                  # (25.0s/1.0x -> 12.5s/2.0x -> 12.5s/6.0x), achieved
                                  # entirely via this multiplier -- GENERATION_DURATION
                                  # is UNCHANGED at 12.5s, so no simulated time / fitness-
                                  # evaluation accuracy was traded away for this speedup.
                                  # This only compresses wall-clock rendering time, not
                                  # simulated seconds, so it's free speed either way.
                                  # NOTE: 6.0 exactly equals MAX_SPEED_MULTIPLIER below,
                                  # so the "+" key has no further headroom at startup
                                  # (only "-" to slow down) until that cap is also raised.

# --- fast-forward display: watch progress periodically instead of either
# staring at 6x-speed chaos every single generation or waiting through every
# one in real time. Most generations run fully headless (as fast as
# possible, no rendering at all); only every Nth is actually shown on
# screen, at DISPLAY_SPEED_MULTIPLIER regardless of whatever speed the user
# currently has dialed in with +/-, so a long fast-forward stretch never
# looks unresponsive/frozen (a lightweight status screen is drawn every
# ~0.2s of real time during it -- see main.Simulation) and the user can
# still see what a representative generation actually looks like without
# babysitting every one. DISPLAY_EVERY_N_GENERATIONS == 1 disables this
# entirely -- every generation is shown, exactly like before this feature
# existed (no speed override, no fast-forwarding, no HUD note).
DISPLAY_EVERY_N_GENERATIONS = 5   # only every Nth generation is rendered; the rest run headless
DISPLAY_SPEED_MULTIPLIER = 1.0      # forced playback speed for the one generation that IS shown

# --- headless-generation execution speed (parallelism + coarser dt) ---
# Two independent levers, BOTH scoped strictly to non-displayed generations
# -- the one generation shown every DISPLAY_EVERY_N_GENERATIONS always runs
# exactly as before (sequential trials, dt=1/FPS), full stop, regardless of
# either setting below.
#
# HEADLESS_TRIAL_WORKERS: non-displayed generations' FITNESS_TRIALS_PER_GENERATION
# trials are independent of each other (same starting population, results
# only combined afterward via averaging -- see evolution.next_generation's
# caller in main.py), so they run concurrently across OS processes via
# ProcessPoolExecutor instead of sequentially. None > 1 means "use this many
# worker processes"; None means "let ProcessPoolExecutor pick (os.cpu_count())".
# Set to 1 to disable parallelism entirely (falls back to the original
# sequential loop) -- useful for debugging or on single-core environments.
HEADLESS_TRIAL_WORKERS = None

# FAST_FORWARD_DT_MULTIPLIER: scales the SIMULATION TIME STEP (dt) used only
# by non-displayed generations' trials -- fewer, larger steps to cover the
# same simulated time faster. Default 1.0 = dt stays (1/FPS), i.e. IDENTICAL
# to today, opt-in only.
#
# THIS IS DELIBERATELY NOT A DURATION CHANGE. GENERATION_DURATION (how many
# simulated seconds each agent gets to live and act) is completely
# unaffected by this setting -- every agent in a non-displayed generation
# still experiences the full GENERATION_DURATION seconds of simulated life,
# every single time, regardless of FAST_FORWARD_DT_MULTIPLIER. What changes
# is only how finely that fixed span of simulated time gets sliced into
# discrete steps. This distinction matters enormously for what evolution
# selects for: shortening GENERATION_DURATION itself would mean 99% of
# generations reward "do well in less time" (a DIFFERENT, easier task --
# less time to forage, less time to encounter threats, systematically lower
# achievable fitness) while the 1-in-N displayed generation would keep
# rewarding "do well over the full 12.5s" -- evolution would end up
# selecting for whatever wins the SHORT task most generations, then getting
# graded on the LONG task only rarely. Coarsening dt instead keeps the task
# itself (12.5 simulated seconds, same food economy, same combat window)
# completely unchanged in every generation; only the numerical precision of
# how movement/collision/eating get resolved within that unchanged span is
# reduced.
#
# Collision-margin check (verified numerically, not assumed -- see
# scratch/benchmark notes): max per-agent-step movement is
# MOVE_SPEED * dt. At the shipped default of 2.0, dt = (1/FPS)*2.0 =
# 1/30s, giving max step = 6.0 * (1/30) = 0.2 world units per step --
# comfortably smaller than every radius a per-frame proximity check relies
# on: 40% of AGENT_RADIUS (0.5), 66.7% of FOOD_RADIUS (0.3), only 25% of
# the actual eating-check radius (AGENT_RADIUS+FOOD_RADIUS=0.8), and 14.3%
# of ATTACK_RANGE (1.4). Since a max step under 0.8 world units can't jump
# clean over something that needs ~0.8 units of clearance to be missed
# entirely, "tunneling" past food/enemies in one step is not geometrically
# possible at this setting (confirmed both by this margin and by a direct
# fixed-seed fitness-delta comparison against dt=1x). World-boundary
# "walls" are enforced by clamping position (see Agent.act), not swept
# collision, so there is no wall-tunneling failure mode to begin with at
# any multiplier. Do not raise this above 2.0 without re-verifying these
# margins -- at 3.0 the max step (0.3) already reaches 100% of FOOD_RADIUS
# and 37.5% of the eating-check radius, eroding the safety margin
# substantially.
FAST_FORWARD_DT_MULTIPLIER = 2.0

# ---------------------------------------------------------------------------
# Hall of fame
# ---------------------------------------------------------------------------
HALL_OF_FAME_DIR = "hall_of_fame"

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
RANDOM_SEED = None                  # set an int for reproducible runs, or None for fully random
GENERATION_BANNER_DURATION = 2.0    # seconds the "Generation X -> Y" banner is shown

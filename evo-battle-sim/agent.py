"""
Agent: an individual creature in the simulation.

Holds physical state (position, energy, age), visual state (color, used for
lineage tracking), and a reference to the small neural network that decides
its behavior every frame based on ray-cast perception of its surroundings.

Nothing about "seek food" or "flee enemies" is programmed here -- act()
just translates whatever the brain outputs into movement/eating/attacking
and applies the resulting energy costs. Any strategy comes purely from
which weights survive evolution.
"""

import math

import numpy as np

import config
from neural_network import NeuralNetwork

# Ray hit-type categories, used internally during raycasting and rendering.
# Fed to the network as a one-hot encoding (see Agent.perceive), not as this
# raw integer -- there's no meaningful order between wall/food/enemy, so
# encoding them on a single ordinal axis would force the network to learn
# arbitrary thresholds instead of a clean categorical signal.
HIT_NONE = 0
HIT_WALL = 1
HIT_FOOD = 2
HIT_ENEMY = 3
HIT_RARE_FOOD = 4  # second food type, see config.RARE_FOOD_* -- own one-hot bit, same pattern


class Agent:
    _next_id = 0

    def __init__(self, x, y, color, brain: NeuralNetwork = None):
        self.id = Agent._next_id
        Agent._next_id += 1

        self.x = x
        self.y = y
        self.heading = np.random.uniform(0, 2 * math.pi)
        self.color = color

        self.brain = brain if brain is not None else NeuralNetwork(
            config.N_INPUTS, config.HIDDEN_LAYER_SIZE, config.N_OUTPUTS
        )

        self.energy = config.START_ENERGY
        self.age = 0.0
        self.alive = True
        self._attack_cooldown = 0.0
        # Temporary speed-boost meter, overnight session Part 2 -- charged by
        # spending currently-held energy (via the 4th "invest" output), decays
        # continuously regardless of investment. See config.py's INVEST_*
        # block for the full mechanic writeup.
        self.boost_charge = 0.0

        # Fitness-relevant stats, accumulated over the agent's lifetime.
        self.energy_collected = 0.0
        self.kills = 0
        self.damage_dealt = 0.0
        self.survival_time = 0.0

        # Transient per-frame event, read by the renderer then cleared each frame.
        self.attack_event = None  # (target_x, target_y) or None

        # Cached ray hits from the last perceive() call -- not used for
        # decision-making itself, kept only so the renderer could optionally
        # visualize vision if desired.
        self.last_ray_hits = []

    # ------------------------------------------------------------------
    # Perception
    # ------------------------------------------------------------------
    def perceive(self, world, agents) -> np.ndarray:
        """Cast NUM_RAYS rays around the agent's heading, plus a guaranteed
        nearest-food/nearest-rare-food/nearest-enemy lookup that can't be
        missed by ray geometry, and build the NN input vector.

        Input layout: [energy, age, boost_charge,
                        (dist, is_wall, is_food, is_rare_food, is_enemy) * NUM_RAYS,
                        nearest_food(dist, sin, cos),
                        nearest_rare_food(dist, sin, cos),
                        nearest_enemy(dist, sin, cos, enemy_energy)]

        boost_charge (overnight session Part 2) is this agent's current
        temporary-speed-boost meter, normalized by config.BOOST_CHARGE_CAP,
        so the network can tell how charged its boost already is instead of
        deciding whether to invest more blind -- see config.py's INVEST_*
        block.

        The rays give coarse "shape of surroundings" (walls, multiple
        objects); the nearest-food/nearest-rare-food/nearest-enemy triple is
        computed by direct distance comparison (not raycasting) so a nearby
        item is never invisible just because it falls between two ray lines
        -- 8 thin zero-width rays miss a food-sized object most of the time
        beyond ~1 unit away, so relying on rays alone left the network blind
        to food/enemies that were genuinely close by. nearest_rare_food is
        ALSO computed at a much larger radius than the other two
        (config.RARE_FOOD_PERCEPTION_RANGE, not RAY_MAX_DISTANCE) -- see
        that config entry's docstring for why (overnight session, Task 1).
        """
        inputs = np.zeros(config.N_INPUTS, dtype=np.float32)
        inputs[0] = min(self.energy / config.MAX_ENERGY, 1.0)
        inputs[1] = min(self.age / config.GENERATION_DURATION, 1.0)
        inputs[2] = min(self.boost_charge / config.BOOST_CHARGE_CAP, 1.0)

        max_r = config.RAY_MAX_DISTANCE

        # Pre-filter candidates once per agent (not once per ray) so the
        # inner ray loop only ever checks objects that could plausibly be
        # hit. world.nearby_food returns BOTH food types mixed together
        # (they share geometry/radius -- see world.Food); split once here
        # for the guaranteed-nearest-REGULAR-food supplement below, rather
        # than re-querying the grid a second time. Rare food gets its own
        # SEPARATE, LARGER-radius query (config.RARE_FOOD_PERCEPTION_RANGE)
        # -- only the guaranteed nearest-rare-food supplement uses the
        # extended range; rays and nearest_food/nearest_enemy are unchanged
        # at max_r (RAY_MAX_DISTANCE), so this is a one-input-block change,
        # not a general perception upgrade.
        nearby_food = world.nearby_food(self.x, self.y, max_r)
        nearby_regular_food = [f for f in nearby_food if not f.is_rare]
        nearby_rare_food = [f for f in world.nearby_food(self.x, self.y, config.RARE_FOOD_PERCEPTION_RANGE)
                             if f.is_rare]
        max_r_sq = max_r * max_r
        nearby_agents = [
            a for a in agents
            if a is not self and a.alive
            and (a.x - self.x) ** 2 + (a.y - self.y) ** 2 <= max_r_sq
        ]

        angle_step = 2 * math.pi / config.NUM_RAYS
        self.last_ray_hits = []
        offset = config.N_STATIC_INPUTS

        for i in range(config.NUM_RAYS):
            angle = self.heading + i * angle_step
            dx, dy = math.cos(angle), math.sin(angle)

            best_dist = max_r
            hit_type = HIT_NONE

            wall_dist = _ray_wall_distance(self.x, self.y, dx, dy, max_r)
            if wall_dist is not None and wall_dist < best_dist:
                best_dist = wall_dist
                hit_type = HIT_WALL

            for food in nearby_food:
                d = _ray_circle_intersect(self.x, self.y, dx, dy, food.x, food.y, food.radius)
                if d is not None and d < best_dist:
                    best_dist = d
                    hit_type = HIT_RARE_FOOD if food.is_rare else HIT_FOOD

            for other in nearby_agents:
                d = _ray_circle_intersect(self.x, self.y, dx, dy, other.x, other.y, config.AGENT_RADIUS)
                if d is not None and d < best_dist:
                    best_dist = d
                    hit_type = HIT_ENEMY

            # One-hot hit type instead of a single ordinal float: wall/food/
            # rare_food/enemy have no meaningful order, so encoding them on
            # one 0..1 axis forced the network to learn arbitrary thresholds
            # instead of a clean signal. "no hit" is implied by all bits
            # being 0.
            inputs[offset] = best_dist / max_r
            if hit_type == HIT_WALL:
                inputs[offset + 1] = 1.0
            elif hit_type == HIT_FOOD:
                inputs[offset + 2] = 1.0
            elif hit_type == HIT_RARE_FOOD:
                inputs[offset + 3] = 1.0
            elif hit_type == HIT_ENEMY:
                inputs[offset + 4] = 1.0
            offset += 5

            self.last_ray_hits.append((angle, best_dist, hit_type))

        # --- guaranteed nearest-food / nearest-rare-food / nearest-enemy supplement ---
        if nearby_regular_food:
            nf = min(nearby_regular_food, key=lambda f: (f.x - self.x) ** 2 + (f.y - self.y) ** 2)
            dist = min(math.hypot(nf.x - self.x, nf.y - self.y), max_r)
            rel_angle = math.atan2(nf.y - self.y, nf.x - self.x) - self.heading
            inputs[offset] = dist / max_r
            inputs[offset + 1] = math.sin(rel_angle)
            inputs[offset + 2] = math.cos(rel_angle)
        else:
            inputs[offset] = 1.0  # "nothing found" == max distance, neutral direction
        offset += 3

        if nearby_rare_food:
            # Normalized by RARE_FOOD_PERCEPTION_RANGE, not max_r -- this
            # input's distance can legitimately exceed max_r (that's the
            # whole point of the extended range), so normalizing by max_r
            # would push values past 1.0 and break the [0,1]-ish convention
            # every other distance input uses.
            rare_max_r = config.RARE_FOOD_PERCEPTION_RANGE
            nrf = min(nearby_rare_food, key=lambda f: (f.x - self.x) ** 2 + (f.y - self.y) ** 2)
            dist = min(math.hypot(nrf.x - self.x, nrf.y - self.y), rare_max_r)
            rel_angle = math.atan2(nrf.y - self.y, nrf.x - self.x) - self.heading
            inputs[offset] = dist / rare_max_r
            inputs[offset + 1] = math.sin(rel_angle)
            inputs[offset + 2] = math.cos(rel_angle)
        else:
            inputs[offset] = 1.0  # "nothing found" == max distance, neutral direction
        offset += 3

        if nearby_agents:
            ne = min(nearby_agents, key=lambda a: (a.x - self.x) ** 2 + (a.y - self.y) ** 2)
            dist = min(math.hypot(ne.x - self.x, ne.y - self.y), max_r)
            rel_angle = math.atan2(ne.y - self.y, ne.x - self.x) - self.heading
            inputs[offset] = dist / max_r
            inputs[offset + 1] = math.sin(rel_angle)
            inputs[offset + 2] = math.cos(rel_angle)
            inputs[offset + 3] = min(ne.energy / config.MAX_ENERGY, 1.0)
        else:
            inputs[offset] = 1.0  # "no enemy nearby" == max distance, neutral direction, 0 energy

        return inputs

    # ------------------------------------------------------------------
    # Decision + action
    # ------------------------------------------------------------------
    def act(self, world, agents, dt: float):
        """Perceive, think, then apply movement / eating / attacking for one frame."""
        if not self.alive:
            return

        self.attack_event = None
        self.age += dt
        self.survival_time += dt
        self._attack_cooldown = max(0.0, self._attack_cooldown - dt)

        inputs = self.perceive(world, agents)
        out = self.brain.forward(inputs)
        move_dx, move_dy, attack_signal, invest_signal = (
            float(out[0]), float(out[1]), float(out[2]), float(out[3])
        )

        # --- investment (overnight session Part 2) ---
        # Decay first (continuous, whether or not the agent invests this
        # frame), then divert up to invest_signal's fraction of the max
        # per-second rate from currently-held energy into boost_charge.
        # Capped by both BOOST_CHARGE_CAP and by self.energy itself -- an
        # agent can never invest energy it doesn't have, and once spent it
        # is gone (no un-invest path); if the agent dies holding boost_charge
        # > 0, that spent energy simply contributed nothing. See config.py's
        # INVEST_* block for the full downside/justification writeup.
        self.boost_charge *= max(0.0, 1.0 - config.BOOST_DECAY_RATE * dt)
        invest_amount = min(invest_signal * config.INVEST_MAX_RATE_PER_SEC * dt, self.energy)
        self.energy -= invest_amount
        self.boost_charge = min(self.boost_charge + invest_amount, config.BOOST_CHARGE_CAP)
        boost_fraction = self.boost_charge / config.BOOST_CHARGE_CAP
        speed_multiplier = 1.0 + (config.BOOST_MAX_SPEED_MULTIPLIER - 1.0) * boost_fraction

        # --- movement ---
        raw_speed = math.hypot(move_dx, move_dy)
        if raw_speed > 1e-6:
            self.heading = math.atan2(move_dy, move_dx)

        norm_speed = min(raw_speed, 1.0)  # tanh outputs can combine to >1 magnitude; clamp
        actual_speed = norm_speed * config.MOVE_SPEED * speed_multiplier  # world units / sec
        if raw_speed > 1e-6:
            step_x = (move_dx / raw_speed) * actual_speed * dt
            step_y = (move_dy / raw_speed) * actual_speed * dt
        else:
            step_x = step_y = 0.0

        self.x = min(max(self.x + step_x, 0.0), config.WORLD_WIDTH)
        self.y = min(max(self.y + step_y, 0.0), config.WORLD_HEIGHT)

        # Moving costs energy proportional to speed; idling is nearly free.
        # Scaled by the SAME speed_multiplier as actual movement -- boosted
        # speed costs proportionally more, not just the investment itself
        # (downside #3 in config.py's INVEST_* writeup: a double energy cost,
        # not a single one-time toll).
        self.energy -= config.MOVE_ENERGY_COST * norm_speed * speed_multiplier * dt
        # Passive metabolism -- staying alive always costs something.
        self.energy -= config.BASE_METABOLISM * dt

        # --- eating ---
        # consume_food_at now returns the TOTAL VALUE gained directly (not a
        # count to multiply) -- see world.py -- since the second food type
        # means different items are worth different amounts.
        gained = world.consume_food_at(self.x, self.y, config.AGENT_RADIUS)
        if gained:
            self.energy = min(self.energy + gained, config.MAX_ENERGY)
            self.energy_collected += gained

        # --- attacking ---
        if attack_signal > 0.5 and self._attack_cooldown <= 0.0:
            # Cooldown engages on any attempt, hit or miss, so a "whiff" is
            # rate-limited exactly like a real attack -- it can't be spammed
            # every frame, and the cost below is comparable in frequency to
            # ATTACK_COST on a landed hit.
            self._attack_cooldown = config.ATTACK_COOLDOWN
            target = self._find_attack_target(agents)
            if target is not None:
                was_alive = target.alive
                target.energy -= config.ATTACK_DAMAGE
                self.energy -= config.ATTACK_COST
                self.damage_dealt += config.ATTACK_DAMAGE
                self.attack_event = (target.x, target.y)
                if was_alive and target.energy <= 0.0:
                    target.alive = False
                    self.kills += 1
            else:
                # Whiffing used to be free, so there was no selection pressure
                # to make the attack decision depend on whether an enemy was
                # actually nearby. This charges a smaller-than-a-real-attack
                # penalty for signalling "attack" with nobody in range.
                self.energy -= config.ATTACK_WHIFF_COST

        self.energy = min(self.energy, config.MAX_ENERGY)

        if self.energy <= 0.0:
            self.alive = False

    def _find_attack_target(self, agents):
        """Nearest living enemy within ATTACK_RANGE, or None."""
        best = None
        best_dist = config.ATTACK_RANGE
        for other in agents:
            if other is self or not other.alive:
                continue
            d = math.hypot(other.x - self.x, other.y - self.y)
            if d <= best_dist:
                best = other
                best_dist = d
        return best

    # ------------------------------------------------------------------
    # Fitness
    # ------------------------------------------------------------------
    def fitness(self) -> float:
        """Weighted combination of energy gathered, time survived, kills, and
        damage dealt. Weights are tunable in config.py so the selection
        pressure can be rebalanced (e.g. reward pacifists vs. rewarding
        aggression) easily. Damage dealt gives partial credit for a fight
        even when it doesn't end in a kill, so aggression has a fitness
        gradient to climb instead of being all-or-nothing on the finishing
        blow.

        Also adds FITNESS_BONUS_FULL_SURVIVAL if this agent made it to the
        end of the generation without dying. Detected via self.age (which
        act() increments by dt every frame, same clock the caller uses to
        decide when a generation ends) rather than a flag set externally by
        the game loop -- self.alive is still True and self.age has reached
        GENERATION_DURATION only for agents who survived the whole thing, so
        this is correct whether fitness() is called from the real
        pygame loop or a headless test harness."""
        base = (
            config.FITNESS_WEIGHT_ENERGY * self.energy_collected
            + config.FITNESS_WEIGHT_SURVIVAL * self.survival_time
            + config.FITNESS_WEIGHT_KILLS * self.kills
            + config.FITNESS_WEIGHT_DAMAGE_DEALT * self.damage_dealt
        )
        if self.alive and self.age >= config.GENERATION_DURATION:
            base += config.FITNESS_BONUS_FULL_SURVIVAL
        return base


# ---------------------------------------------------------------------------
# Geometry helpers (module-level, pure functions -- no agent state needed)
# ---------------------------------------------------------------------------

def _ray_wall_distance(ox, oy, dx, dy, max_dist):
    """Distance from (ox,oy) heading (dx,dy) to the nearest world boundary,
    or None if no boundary is hit within max_dist."""
    best = None
    if dx > 1e-9:
        t = (config.WORLD_WIDTH - ox) / dx
        if 0 <= t <= max_dist:
            best = t if best is None else min(best, t)
    elif dx < -1e-9:
        t = (0.0 - ox) / dx
        if 0 <= t <= max_dist:
            best = t if best is None else min(best, t)
    if dy > 1e-9:
        t = (config.WORLD_HEIGHT - oy) / dy
        if 0 <= t <= max_dist:
            best = t if best is None else min(best, t)
    elif dy < -1e-9:
        t = (0.0 - oy) / dy
        if 0 <= t <= max_dist:
            best = t if best is None else min(best, t)
    return best


def _ray_circle_intersect(ox, oy, dx, dy, cx, cy, r):
    """Nearest non-negative distance along ray (ox,oy)+t*(dx,dy) (dx,dy unit
    length) to circle (cx,cy,r), or None if the ray misses it."""
    lx, ly = cx - ox, cy - oy
    proj = lx * dx + ly * dy
    if proj < 0:
        # Circle center is behind the ray origin -- only a hit if we start inside it.
        if lx * lx + ly * ly <= r * r:
            return 0.0
        return None

    closest_x, closest_y = ox + proj * dx, oy + proj * dy
    dist_sq = (closest_x - cx) ** 2 + (closest_y - cy) ** 2
    r_sq = r * r
    if dist_sq > r_sq:
        return None

    half_chord = math.sqrt(r_sq - dist_sq)
    t = proj - half_chord
    if t < 0:
        t = proj + half_chord
        if t < 0:
            return None
    return t

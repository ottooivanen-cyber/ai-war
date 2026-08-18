"""
World: the shared 2D environment agents live in.

Owns food (spawning, regeneration, consumption) and provides the spatial
query agents need for raycasting (nearby food), backed by a simple uniform
grid so that lookup doesn't have to scan every food item every frame.
"""

import random
from collections import defaultdict

import config


class Food:
    __slots__ = ("x", "y", "radius", "is_rare", "value")

    def __init__(self, x, y, is_rare: bool = False):
        self.x = x
        self.y = y
        self.radius = config.FOOD_RADIUS
        # Second food type (see config.RARE_FOOD_*): same radius/geometry as
        # regular food, just worth more and far scarcer -- value carried on
        # the instance so consume_food_at can credit the right amount
        # without every caller needing to know which type it picked up.
        self.is_rare = is_rare
        self.value = config.RARE_FOOD_ENERGY_VALUE if is_rare else config.FOOD_ENERGY_VALUE


class World:
    def __init__(self):
        self.width = config.WORLD_WIDTH
        self.height = config.WORLD_HEIGHT
        self.food = []
        self._grid = defaultdict(list)

        # --- spatial food-density zones (see config.FOOD_ZONE_MULTIPLIERS) ---
        # Equal-width vertical bands across the x-axis, left-to-right in
        # multiplier order. Multipliers are RELATIVE weights -- normalizing
        # by their sum here means the per-zone spawn rate/cap always sums
        # back to exactly FOOD_SPAWN_RATE/MAX_FOOD regardless of what
        # absolute numbers config.FOOD_ZONE_MULTIPLIERS uses, so the total
        # food economy is unchanged from the old uniform version; only its
        # spatial distribution differs.
        multipliers = config.FOOD_ZONE_MULTIPLIERS
        self._n_zones = len(multipliers)
        self._zone_width = self.width / self._n_zones
        weight_sum = sum(multipliers)
        self._zone_spawn_rates = [config.FOOD_SPAWN_RATE * m / weight_sum for m in multipliers]
        self._zone_caps = [int(round(config.MAX_FOOD * m / weight_sum)) for m in multipliers]
        self._zone_accumulators = [0.0] * self._n_zones
        self._zone_food_counts = [0] * self._n_zones  # kept in sync on every spawn/consume

        # --- second food type (see config.RARE_FOOD_*) -- deliberately its
        # own single global accumulator/cap, NOT folded into the zone
        # machinery above: rare food spawns uniformly across the whole
        # world regardless of zone, so its scarcity is the only risk lever,
        # kept separate from the zones' crowding-based risk.
        self._rare_food_accumulator = 0.0
        self._rare_food_count = 0

    def zone_index(self, x: float) -> int:
        """Which food-density zone an x-coordinate falls in (clamped to a
        valid index for the x==width edge). Public/side-effect-free so
        diagnostics can classify agent positions the same way World does."""
        idx = int(x // self._zone_width)
        return min(max(idx, 0), self._n_zones - 1)

    # ------------------------------------------------------------------
    def reset(self):
        """Wipe and reseed the world -- called at the start of every generation."""
        self.food = []
        self._zone_accumulators = [0.0] * self._n_zones
        self._zone_food_counts = [0] * self._n_zones
        self._rare_food_accumulator = 0.0
        self._rare_food_count = 0
        # Seed each zone to half ITS OWN cap (same "half of cap" initial-fill
        # ratio the old uniform version used for the world as a whole), so a
        # rich zone starts already-denser rather than converging to it only
        # after several seconds of spawning.
        for zone_idx in range(self._n_zones):
            for _ in range(self._zone_caps[zone_idx] // 2):
                self._spawn_random_food(zone_idx)
        # Same "half of cap" seeding convention for rare food.
        for _ in range(config.MAX_RARE_FOOD // 2):
            self._spawn_random_food(zone_idx=None, is_rare=True)
        self._rebuild_grid()

    # ------------------------------------------------------------------
    # Spatial grid helpers
    # ------------------------------------------------------------------
    def _cell(self, x, y):
        return (int(x // config.GRID_CELL_SIZE), int(y // config.GRID_CELL_SIZE))

    def _rebuild_grid(self):
        self._grid = defaultdict(list)
        for f in self.food:
            self._grid[self._cell(f.x, f.y)].append(f)

    # ------------------------------------------------------------------
    # Per-frame updates
    # ------------------------------------------------------------------
    def update(self, dt: float):
        """Regenerate food over time (each zone independently capped at its
        own share of MAX_FOOD, rare food capped globally at MAX_RARE_FOOD --
        see __init__), then refresh the grid."""
        for zone_idx in range(self._n_zones):
            if self._zone_food_counts[zone_idx] < self._zone_caps[zone_idx]:
                self._zone_accumulators[zone_idx] += self._zone_spawn_rates[zone_idx] * dt
                while (self._zone_accumulators[zone_idx] >= 1.0
                       and self._zone_food_counts[zone_idx] < self._zone_caps[zone_idx]):
                    self._spawn_random_food(zone_idx)
                    self._zone_accumulators[zone_idx] -= 1.0
        if self._rare_food_count < config.MAX_RARE_FOOD:
            self._rare_food_accumulator += config.RARE_FOOD_SPAWN_RATE * dt
            while (self._rare_food_accumulator >= 1.0
                   and self._rare_food_count < config.MAX_RARE_FOOD):
                self._spawn_random_food(zone_idx=None, is_rare=True)
                self._rare_food_accumulator -= 1.0
        self._rebuild_grid()

    def _spawn_random_food(self, zone_idx: int = None, is_rare: bool = False):
        """zone_idx=None spawns uniformly across the whole world (used for
        rare food, always, and for anything else that doesn't care about
        zones); otherwise x is drawn from within that zone's band (regular
        food only -- rare food is never zone-weighted, see config.RARE_FOOD_*).
        Either way, the appropriate count (_zone_food_counts for regular
        food, _rare_food_count for rare) is kept in sync with the ACTUAL
        resulting x/type, not just the request, so it's correct even in the
        (practically unreachable) float-edge case."""
        if zone_idx is None:
            x = random.uniform(0, self.width)
        else:
            x_min = zone_idx * self._zone_width
            x = random.uniform(x_min, x_min + self._zone_width)
        y = random.uniform(0, self.height)
        self.food.append(Food(x, y, is_rare=is_rare))
        if is_rare:
            self._rare_food_count += 1
        else:
            self._zone_food_counts[self.zone_index(x)] += 1

    def spawn_death_burst(self, x, y, extra_count: int = 0):
        """A creature died here -- its energy recycles back into the
        ecosystem as food instead of just vanishing. Still gated by the
        GLOBAL MAX_FOOD (not the local zone's cap) -- death bursts are
        rare/small/opportunistic, deliberately not worth the extra
        complexity of also respecting the dying agent's zone cap.

        extra_count (see config.DEATH_BURST_ENERGY_DIVISOR/_EXTRA_MAX): bonus
        items on top of the base DEATH_FOOD_BURST_COUNT, for scaling a kill's
        payoff by the victim's foraging success -- 0 (the default) means
        identical behavior to before this was added, so any caller that
        doesn't care about this still works unchanged.

        (x, y) is accepted for call-site compatibility (a death happened
        there) but is DELIBERATELY UNUSED for placement -- ecological-
        advantage isolation test, post 4 failed combat/energy-economy
        exploration attempts that all showed the same shape (climb ~20-30
        gens, plateau, survivor counts collapse from ~10/40 to 3-9/40)
        regardless of the exact damage/energy numbers tried. Recycled food
        used to cluster right at the kill site, handing the killer -- who
        is, by definition, standing right there -- first-mover access to it
        on top of having just removed a competitor from the shared food
        pool. That's a LOCATIONAL/opportunistic advantage layered on top of
        competitor removal, separate from both (a) how much energy gets
        recycled (unchanged: same item count as before) and (b) whether
        killing removes a competitor at all (unchanged: still does). Now
        scattered uniformly across the whole world via the same
        _spawn_random_food(zone_idx=None) regular food spawning already
        uses, same as any other food item -- a killer gets no better chance
        at it than any other agent. Isolates whether combat's dominance
        comes from this specific proximity payoff, or persists even without
        it (which would point to competitor-elimination itself, independent
        of any burst, as the real advantage -- see the exploration report
        this change shipped with for which one was found)."""
        count = config.DEATH_FOOD_BURST_COUNT + max(0, min(extra_count, config.DEATH_BURST_EXTRA_MAX))
        for _ in range(count):
            if len(self.food) >= config.MAX_FOOD:
                break
            self._spawn_random_food(zone_idx=None)
        self._rebuild_grid()

    # ------------------------------------------------------------------
    # Queries used by agents
    # ------------------------------------------------------------------
    def nearby_food(self, x, y, radius):
        """Return food items within `radius` of (x, y), using the spatial grid
        to only scan nearby cells instead of the entire food list.

        Profiled: candidate counts per call are small (MAX_FOOD/grid-cell-count
        is only ~2 items/cell, and this scans a 5x5=25-cell neighborhood at
        RAY_MAX_DISTANCE -- roughly 40-50 candidates after the circular
        filter), too small for numpy array-construction overhead to reliably
        beat a plain Python loop, so this stays a Python loop -- just with
        `self._grid.get` hoisted out of the 25-iteration nested loop instead
        of re-resolving that attribute lookup every iteration. Selection
        logic/output is byte-for-byte identical to before."""
        cell_radius = int(radius // config.GRID_CELL_SIZE) + 1
        cx, cy = self._cell(x, y)
        radius_sq = radius * radius
        grid_get = self._grid.get
        result = []
        for gx in range(cx - cell_radius, cx + cell_radius + 1):
            for gy in range(cy - cell_radius, cy + cell_radius + 1):
                bucket = grid_get((gx, gy))
                if not bucket:
                    continue
                for f in bucket:
                    if (f.x - x) ** 2 + (f.y - y) ** 2 <= radius_sq:
                        result.append(f)
        return result

    def consume_food_at(self, x, y, radius):
        """Remove food overlapping the circle at (x, y, radius) and return
        the TOTAL VALUE gained (a float, not a count -- since the second
        food type means different items can be worth different amounts,
        see config.RARE_FOOD_ENERGY_VALUE). 0.0 (falsy, same as the old
        int 0) if nothing was eaten.

        Uses the spatial grid (same structure nearby_food already relies on,
        same cell_radius formula) instead of scanning every food item in the
        world -- this is called once per agent per frame, and the eating
        radius is tiny (AGENT_RADIUS+FOOD_RADIUS, well under one grid cell),
        so in the overwhelming majority of frames zero candidates are found
        and the function returns immediately without ever touching most of
        self.food. Selection criteria (squared-distance <= eat_radius_sq)
        and the resulting self.food/grid state are identical to the old
        full-scan version -- only which food items get *looked at* changes,
        not which ones get removed."""
        eat_radius = radius + config.FOOD_RADIUS
        eat_radius_sq = eat_radius * eat_radius
        cell_radius = int(eat_radius // config.GRID_CELL_SIZE) + 1
        cx, cy = self._cell(x, y)

        eaten_set = None
        for gx in range(cx - cell_radius, cx + cell_radius + 1):
            for gy in range(cy - cell_radius, cy + cell_radius + 1):
                bucket = self._grid.get((gx, gy))
                if not bucket:
                    continue
                for f in bucket:
                    if (f.x - x) ** 2 + (f.y - y) ** 2 <= eat_radius_sq:
                        if eaten_set is None:
                            eaten_set = set()
                        eaten_set.add(f)  # Food has no custom __eq__/__hash__, so this is identity-based

        if not eaten_set:
            return 0.0

        total_value = 0.0
        for f in eaten_set:
            total_value += f.value
            if f.is_rare:
                self._rare_food_count -= 1
            else:
                self._zone_food_counts[self.zone_index(f.x)] -= 1
        self.food = [f for f in self.food if f not in eaten_set]
        self._rebuild_grid()
        return total_value

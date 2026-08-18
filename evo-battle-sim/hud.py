"""
HUD: on-screen readouts (generation, population, fitness) and a small live
line chart of best/average fitness across the whole run, drawn each frame
in the corner of the window. Also draws the "Generation X -> Y" transition
banner.
"""

import pygame

import config


class HUD:
    def __init__(self, font: pygame.font.Font, small_font: pygame.font.Font):
        self.font = font
        self.small_font = small_font
        self.chart_rect = pygame.Rect(config.WINDOW_WIDTH - 220, 10, 210, 110)

    # ------------------------------------------------------------------
    def draw(self, screen, stats: dict):
        lines = [
            f"Generation: {stats['generation']}",
            f"Alive: {stats['alive']} / {config.POPULATION_SIZE}",
            f"Best fitness (this gen): {stats['best_fitness']:.1f}",
            f"Avg fitness (this gen): {stats['avg_fitness']:.1f}",
            f"Gens since improvement: {stats['generations_since_improvement']} / {config.STAGNATION_GENERATIONS}",
            f"Diversity: {stats['diversity']:.3f}  (mutation x{stats['mutation_boost']:.2f})",
            f"Time left: {stats['time_left']:.1f}s   Speed: x{stats['speed_multiplier']:.2f}",
        ]
        # Only shown when multi-trial fitness averaging is actually active
        # (FITNESS_TRIALS_PER_GENERATION > 1) -- see config.py -- so the HUD
        # stays identical to before when it's set to 1.
        if stats.get("trials_total", 1) > 1:
            lines.append(f"Trial: {stats['trial_num']} / {stats['trials_total']}")
        # Only shown for a generation actually picked out by
        # DISPLAY_EVERY_N_GENERATIONS (see config.py) -- explains to the
        # player why THIS generation is visible/slow while others fast-
        # forwarded past. Absent whenever DISPLAY_EVERY_N_GENERATIONS==1,
        # so the HUD stays identical to before that feature existed.
        if stats.get("is_display_generation"):
            lines.append(
                f"Showing generation {stats['generation']} "
                f"(next display: {stats['next_display_generation']})"
            )
        y = 10
        for line in lines:
            surf = self.font.render(line, True, (230, 230, 230))
            screen.blit(surf, (10, y))
            y += surf.get_height() + 2

        if stats.get("paused"):
            surf = self.font.render("PAUSED", True, (255, 210, 60))
            screen.blit(surf, (10, y + 6))

        self._draw_chart(screen, stats["best_history"], stats["avg_history"])

    # ------------------------------------------------------------------
    def _draw_chart(self, screen, best_history, avg_history):
        rect = self.chart_rect
        pygame.draw.rect(screen, (30, 30, 40), rect)
        pygame.draw.rect(screen, (90, 90, 110), rect, 1)

        label = self.small_font.render("Fitness per generation", True, (200, 200, 200))
        screen.blit(label, (rect.x + 4, rect.y + 2))

        if len(best_history) < 2:
            return

        top = max(max(best_history), 1e-6)
        n = len(best_history)
        plot_rect = pygame.Rect(rect.x + 4, rect.y + 18, rect.width - 8, rect.height - 24)

        def to_points(series):
            points = []
            for i, v in enumerate(series):
                px = plot_rect.x + (i / max(1, n - 1)) * plot_rect.width
                py = plot_rect.y + plot_rect.height - (v / top) * plot_rect.height
                points.append((px, py))
            return points

        pygame.draw.lines(screen, (90, 200, 255), False, to_points(best_history), 2)
        pygame.draw.lines(screen, (255, 170, 60), False, to_points(avg_history), 2)

        best_lbl = self.small_font.render("best", True, (90, 200, 255))
        avg_lbl = self.small_font.render("avg", True, (255, 170, 60))
        screen.blit(best_lbl, (rect.x + 4, rect.bottom - 16))
        screen.blit(avg_lbl, (rect.x + 44, rect.bottom - 16))

    # ------------------------------------------------------------------
    def draw_generation_banner(self, screen, text, alpha):
        text_surf = self.font.render(text, True, (255, 255, 255))
        w, h = text_surf.get_size()
        pad = 14
        box = pygame.Surface((w + pad * 2, h + pad * 2), pygame.SRCALPHA)
        box.fill((20, 20, 30, int(180 * alpha)))
        box.blit(text_surf, (pad, pad))
        rect = box.get_rect(center=(config.WINDOW_WIDTH // 2, 60))
        screen.blit(box, rect)

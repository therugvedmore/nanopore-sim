"""
Langevin Dynamics Simulator for Nanopore Sequencing
=====================================================
Simulates stochastic translocation of a charged polymer (DNA)
through a solid-state nanopore using an overdamped Langevin equation.

Physics:
    γ·v = F_internal + F_ext + ξ(t)
    where ξ(t) is Gaussian white noise (fluctuation-dissipation theorem)

Author: Nanopore Sim Project
"""

import pygame
import numpy as np
import csv
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ─────────────────────────────────────────────
#  CONSTANTS & DEFAULTS
# ─────────────────────────────────────────────
WIN_W, WIN_H = 1280, 820
SIM_W, SIM_H = 820, 580        # physics canvas
GRAPH_H      = 160             # current-trace panel
PANEL_W      = 460             # right control panel

FPS          = 60
DT           = 0.08            # Langevin time step

N_BEADS      = 50
R_BEAD       = 6.0             # bead radius (px)
BEAD_MASS    = 1.0

# Spring (FENE / Hookean)
K_SPRING     = 2.5
R0           = 18.0            # equilibrium bond length (px)

# Lennard-Jones excluded volume
EPS_LJ       = 0.8
SIGMA_LJ     = 10.0

# Membrane geometry
MEM_Y        = SIM_H // 2      # membrane y-position
PORE_X       = SIM_W // 2
PORE_R       = 30              # pore radius (px)
MEM_THICK    = 12              # membrane half-thickness

# Defaults (overridden by sliders)
DEFAULT_VOLTAGE = 0.6          # pV·e units  (effective force magnitude)
DEFAULT_TEMP    = 1.2          # kT units
DEFAULT_GAMMA   = 2.5          # friction

# Segmented pore: friction ramps inside pore
PORE_GAMMA_MULT = 3.5          # viscosity multiplier inside pore

# Current trace
TRACE_LEN    = 600             # data points shown
BASELINE_G   = 1.0             # open-pore conductance (nS·arb)
VOL_EXCL     = 0.04            # conductance drop per bead in pore

# Colors
C_BG         = (8,  12,  22)
C_CIS        = (12, 24,  45)
C_TRANS      = (8,  30,  20)
C_MEM        = (40, 45,  60)
C_PORE       = (80, 90, 110)
C_ACCENT     = (0, 210, 180)
C_RED        = (255, 80,  60)
C_BLUE       = (60, 120, 255)
C_YELLOW     = (255, 210,  0)
C_WHITE      = (220, 230, 240)
C_GRAPH_BG   = (6,  10,  18)
C_GRAPH_LINE = (0, 220, 180)
C_PANEL      = (14, 18,  30)
C_SLIDER_BG  = (30, 35,  52)
C_SLIDER_FG  = (0, 210, 180)


# ─────────────────────────────────────────────
#  DATA CLASSES
# ─────────────────────────────────────────────
@dataclass
class TranslocationEvent:
    start_time: float
    end_time:   float  = 0.0
    peak_drop:  float  = 0.0

    @property
    def dwell_time(self):
        return self.end_time - self.start_time


@dataclass
class SimParams:
    voltage: float = DEFAULT_VOLTAGE
    temp:    float = DEFAULT_TEMP
    gamma:   float = DEFAULT_GAMMA
    noise_on: bool = True
    voltage_on: bool = True


# ─────────────────────────────────────────────
#  PHYSICS ENGINE
# ─────────────────────────────────────────────
class BeadSpringChain:
    """
    Bead-spring polymer in 2-D.
    Overdamped Langevin integration (Euler-Maruyama):
        x(t+dt) = x(t) + (F_total / γ_eff) * dt + sqrt(2 kT dt / γ_eff) * η
    """

    def __init__(self, n: int, params: SimParams):
        self.n = n
        self.params = params
        self.reset()

    def reset(self):
        """Place polymer coiled above the membrane in the cis chamber."""
        cx = SIM_W // 2
        cy = MEM_Y - 120
        spacing = R0 * 0.9
        self.pos = np.zeros((self.n, 2))
        for i in range(self.n):
            angle = i * 0.45
            r = spacing * 0.6 * np.sqrt(i)
            self.pos[i] = [cx + r * np.cos(angle),
                           cy + r * np.sin(angle)]
        self.pos = np.clip(self.pos,
                           [R_BEAD, R_BEAD],
                           [SIM_W - R_BEAD, SIM_H - R_BEAD])
        self.vel = np.zeros_like(self.pos)
        self.forces = np.zeros_like(self.pos)
        self.in_pore = np.zeros(self.n, dtype=bool)
        self.tethered_idx: Optional[int] = None
        self.tether_pos: Optional[np.ndarray] = None

    # ── force calculations ──────────────────────
    def _spring_forces(self):
        F = np.zeros_like(self.pos)
        for i in range(self.n - 1):
            dr = self.pos[i + 1] - self.pos[i]
            dist = np.linalg.norm(dr) + 1e-9
            # Hookean spring: F = -k*(dist - R0)*r_hat
            f_mag = K_SPRING * (dist - R0)
            f_vec = f_mag * dr / dist
            F[i]     += f_vec
            F[i + 1] -= f_vec
        return F

    def _lj_forces(self):
        """Lennard-Jones for excluded volume between non-bonded beads."""
        F = np.zeros_like(self.pos)
        # Only check pairs separated by > 2 beads (skip bonded)
        for i in range(self.n - 2):
            for j in range(i + 2, self.n):
                dr = self.pos[j] - self.pos[i]
                r2 = np.dot(dr, dr)
                rc2 = (2.5 * SIGMA_LJ) ** 2
                if r2 > rc2:
                    continue
                r2 = max(r2, (0.7 * SIGMA_LJ) ** 2)
                s2 = SIGMA_LJ ** 2 / r2
                s6 = s2 ** 3
                s12 = s6 ** 2
                f_mag = 24 * EPS_LJ * (2 * s12 - s6) / r2
                f_vec = f_mag * dr
                F[i] -= f_vec
                F[j] += f_vec
        return F

    def _electric_forces(self):
        """Localised E-field inside the pore only."""
        F = np.zeros_like(self.pos)
        if not self.params.voltage_on:
            return F
        V = self.params.voltage
        for i in range(self.n):
            x, y = self.pos[i]
            in_x = abs(x - PORE_X) < PORE_R
            in_y = abs(y - MEM_Y) < MEM_THICK + R_BEAD * 2
            if in_x and in_y:
                # Force drives bead downward (cis → trans)
                F[i, 1] += V * 8.0
        return F

    def _wall_forces(self):
        """Membrane wall with pore opening."""
        F = np.zeros_like(self.pos)
        for i in range(self.n):
            x, y = self.pos[i]
            near_mem = abs(y - MEM_Y) < MEM_THICK + R_BEAD
            in_pore_x = abs(x - PORE_X) < PORE_R

            if near_mem and not in_pore_x:
                # Hard repulsion from membrane
                if y < MEM_Y:
                    overlap = (MEM_Y - MEM_THICK - R_BEAD) - y
                    if overlap < 0:
                        F[i, 1] += 40.0 * (-overlap)
                else:
                    overlap = y - (MEM_Y + MEM_THICK + R_BEAD)
                    if overlap < 0:
                        F[i, 1] -= 40.0 * (-overlap)

            # Box boundaries
            margin = R_BEAD + 2
            if x < margin:        F[i, 0] += 30 * (margin - x)
            if x > SIM_W - margin: F[i, 0] -= 30 * (x - (SIM_W - margin))
            if y < margin:        F[i, 1] += 30 * (margin - y)
            if y > SIM_H - margin: F[i, 1] -= 30 * (y - (SIM_H - margin))
        return F

    def _tether_force(self):
        F = np.zeros_like(self.pos)
        if self.tethered_idx is not None and self.tether_pos is not None:
            dr = self.tether_pos - self.pos[self.tethered_idx]
            F[self.tethered_idx] = 15.0 * dr
        return F

    # ── local friction γ(z): segmented pore ────
    def _local_gamma(self):
        gamma_arr = np.full(self.n, self.params.gamma)
        for i in range(self.n):
            x, y = self.pos[i]
            in_pore_x = abs(x - PORE_X) < PORE_R
            in_pore_y = abs(y - MEM_Y) < MEM_THICK + R_BEAD
            if in_pore_x and in_pore_y:
                # Gaussian profile: tightest at center
                dz = abs(y - MEM_Y) / (MEM_THICK + R_BEAD)
                factor = 1 + (PORE_GAMMA_MULT - 1) * np.exp(-2 * dz ** 2)
                gamma_arr[i] *= factor
        return gamma_arr

    # ── integration step ─────────────────────
    def step(self):
        F  = self._spring_forces()
        F += self._lj_forces()
        F += self._electric_forces()
        F += self._wall_forces()
        F += self._tether_force()
        self.forces = F.copy()

        gamma_arr = self._local_gamma()
        kT        = self.params.temp

        for i in range(self.n):
            g = gamma_arr[i]
            # Deterministic drift
            drift = (F[i] / g) * DT
            # Stochastic noise: sqrt(2 kT dt / γ) * N(0,1)
            if self.params.noise_on:
                noise_std = np.sqrt(2 * kT * DT / g)
                noise     = noise_std * np.random.randn(2)
            else:
                noise = np.zeros(2)
            self.pos[i] += drift + noise

        # Update in-pore mask
        for i in range(self.n):
            x, y = self.pos[i]
            self.in_pore[i] = (abs(x - PORE_X) < PORE_R and
                               abs(y - MEM_Y) < MEM_THICK + R_BEAD * 2)

    # ── conductance sensing ──────────────────
    def conductance(self) -> float:
        n_in = np.sum(self.in_pore)
        delta_g = n_in * VOL_EXCL
        return max(BASELINE_G - delta_g, 0.02)

    # ── tension colour per bead ──────────────
    def tension_color(self, i: int) -> Tuple[int, int, int]:
        F_mag = np.linalg.norm(self.forces[i])
        t = min(F_mag / 35.0, 1.0)
        r = int(C_BLUE[0] + (C_RED[0] - C_BLUE[0]) * t)
        g = int(C_BLUE[1] + (C_RED[1] - C_BLUE[1]) * t)
        b = int(C_BLUE[2] + (C_RED[2] - C_BLUE[2]) * t)
        return (r, g, b)


# ─────────────────────────────────────────────
#  UI HELPERS
# ─────────────────────────────────────────────
class Slider:
    def __init__(self, rect, label, vmin, vmax, value, fmt=".2f"):
        self.rect  = pygame.Rect(rect)
        self.label = label
        self.vmin  = vmin
        self.vmax  = vmax
        self.value = value
        self.fmt   = fmt
        self.dragging = False

    def draw(self, surf, font):
        pygame.draw.rect(surf, C_SLIDER_BG, self.rect, border_radius=6)
        t = (self.value - self.vmin) / (self.vmax - self.vmin)
        fw = int(self.rect.width * t)
        fill_rect = pygame.Rect(self.rect.x, self.rect.y, fw, self.rect.height)
        pygame.draw.rect(surf, C_SLIDER_FG, fill_rect, border_radius=6)
        pygame.draw.rect(surf, C_ACCENT, self.rect, 1, border_radius=6)

        val_str = f"{self.value:{self.fmt}}"
        lbl = font.render(f"{self.label}: {val_str}", True, C_WHITE)
        surf.blit(lbl, (self.rect.x, self.rect.y - 20))

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.dragging = True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        if event.type == pygame.MOUSEMOTION and self.dragging:
            t = (event.pos[0] - self.rect.x) / self.rect.width
            t = np.clip(t, 0, 1)
            self.value = self.vmin + t * (self.vmax - self.vmin)


class Toggle:
    def __init__(self, pos, label, state=True):
        self.pos   = pos
        self.label = label
        self.state = state
        self.rect  = pygame.Rect(pos[0], pos[1], 44, 22)

    def draw(self, surf, font):
        col = C_ACCENT if self.state else C_SLIDER_BG
        pygame.draw.rect(surf, col, self.rect, border_radius=11)
        pygame.draw.rect(surf, C_WHITE, self.rect, 1, border_radius=11)
        cx = self.rect.x + (28 if self.state else 6)
        cy = self.rect.centery
        pygame.draw.circle(surf, C_WHITE, (cx, cy), 8)
        lbl = font.render(self.label, True, C_WHITE)
        surf.blit(lbl, (self.rect.right + 10, self.rect.y))

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.state = not self.state
                return True
        return False


# ─────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────
class NanoporeApp:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("Langevin Dynamics — Nanopore Sequencing Simulator")
        self.clock  = pygame.time.Clock()

        self.font_sm = pygame.font.SysFont("Consolas", 13)
        self.font_md = pygame.font.SysFont("Consolas", 15)
        self.font_lg = pygame.font.SysFont("Consolas", 18, bold=True)
        self.font_xl = pygame.font.SysFont("Consolas", 22, bold=True)

        # Surfaces
        self.sim_surf   = pygame.Surface((SIM_W, SIM_H))
        self.graph_surf = pygame.Surface((SIM_W, GRAPH_H))
        self.panel_surf = pygame.Surface((PANEL_W, WIN_H))

        # Simulation state
        self.params = SimParams()
        self.chain  = BeadSpringChain(N_BEADS, self.params)

        # Current trace
        self.trace      = deque([BASELINE_G] * TRACE_LEN, maxlen=TRACE_LEN)
        self.sim_time   = 0.0
        self.running    = True
        self.paused     = False

        # Translocation event tracking
        self.events: List[TranslocationEvent] = []
        self.current_event: Optional[TranslocationEvent] = None

        # Data export
        os.makedirs("../data", exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = f"../data/current_trace_{ts}.csv"
        self.csv_rows: List[Tuple] = []

        # Mouse tether
        self.tethering     = False
        self.drag_start    = None
        self.selected_bead = None

        # Stats
        self.translocations = 0
        self.dwell_times: List[float] = []
        self.peak_drops:  List[float] = []

        self._build_ui()

    def _build_ui(self):
        px = SIM_W + 20
        self.sl_voltage = Slider((px, 80,  PANEL_W - 40, 18), "Voltage (V)", 0.0, 2.0, self.params.voltage)
        self.sl_temp    = Slider((px, 160, PANEL_W - 40, 18), "Temperature (T)", 0.1, 4.0, self.params.temp)
        self.sl_gamma   = Slider((px, 240, PANEL_W - 40, 18), "Viscosity (γ)",   0.5, 8.0, self.params.gamma)

        self.tg_noise   = Toggle((px, 310), "Thermal Noise")
        self.tg_voltage = Toggle((px, 350), "Electric Field")

    # ── drawing routines ────────────────────
    def _draw_sim(self):
        s = self.sim_surf
        s.fill(C_BG)

        # Cis chamber (top)
        pygame.draw.rect(s, C_CIS, (0, 0, SIM_W, MEM_Y))
        # Trans chamber (bottom)
        pygame.draw.rect(s, C_TRANS, (0, MEM_Y, SIM_W, SIM_H - MEM_Y))

        # Membrane
        pygame.draw.rect(s, C_MEM, (0, MEM_Y - MEM_THICK, SIM_W, MEM_THICK * 2))

        # Pore opening – highlight
        pore_rect = pygame.Rect(PORE_X - PORE_R, MEM_Y - MEM_THICK,
                                PORE_R * 2, MEM_THICK * 2)
        pygame.draw.rect(s, C_BG, pore_rect)
        pygame.draw.rect(s, C_PORE, pore_rect, 1)
        # Glow when current drops
        g_now = self.trace[-1]
        drop_frac = max(0, 1 - g_now / BASELINE_G)
        if drop_frac > 0.05:
            glow_col = (int(0 + 255 * drop_frac), int(200 * (1 - drop_frac)), 0)
            pygame.draw.rect(s, glow_col, pore_rect.inflate(4, 4), 2, border_radius=4)

        # E-field arrows in pore zone
        if self.params.voltage_on and self.params.voltage > 0.05:
            for yy in range(MEM_Y - 40, MEM_Y + 55, 18):
                ax = PORE_X
                alpha = min(int(self.params.voltage / 2.0 * 180), 180)
                pygame.draw.line(s, (*C_YELLOW, alpha), (ax, yy - 6), (ax, yy + 6), 1)
                pygame.draw.polygon(s, (*C_YELLOW, alpha),
                                    [(ax, yy + 8), (ax - 4, yy + 2), (ax + 4, yy + 2)])

        # Bonds
        for i in range(self.chain.n - 1):
            p1 = (int(self.chain.pos[i][0]), int(self.chain.pos[i][1]))
            p2 = (int(self.chain.pos[i + 1][0]), int(self.chain.pos[i + 1][1]))
            col = self.chain.tension_color(i)
            pygame.draw.line(s, col, p1, p2, 2)

        # Beads
        for i in range(self.chain.n):
            x, y = int(self.chain.pos[i][0]), int(self.chain.pos[i][1])
            col  = self.chain.tension_color(i)
            if self.chain.in_pore[i]:
                col = C_ACCENT
            r = int(R_BEAD)
            pygame.draw.circle(s, col, (x, y), r)
            if i == self.chain.tethered_idx:
                pygame.draw.circle(s, C_YELLOW, (x, y), r + 3, 2)

        # Labels
        lbl = self.font_sm.render("CIS CHAMBER", True, (60, 100, 160))
        s.blit(lbl, (10, 10))
        lbl2 = self.font_sm.render("TRANS CHAMBER", True, (40, 130, 80))
        s.blit(lbl2, (10, MEM_Y + 10))

        # Bead-in-pore count
        n_in = int(np.sum(self.chain.in_pore))
        if n_in:
            txt = self.font_sm.render(f"{n_in} bead(s) in pore", True, C_ACCENT)
            s.blit(txt, (PORE_X + PORE_R + 8, MEM_Y - 8))

        self.screen.blit(s, (0, 0))

    def _draw_graph(self):
        s = self.graph_surf
        s.fill(C_GRAPH_BG)

        # Grid
        for pct in [0.25, 0.5, 0.75]:
            y = int(GRAPH_H * pct)
            pygame.draw.line(s, (25, 35, 50), (0, y), (SIM_W, y))

        # Trace
        pts = list(self.trace)
        g_min, g_max = 0.0, BASELINE_G * 1.05
        def gy(v):
            t = (v - g_min) / (g_max - g_min)
            return int(GRAPH_H - t * GRAPH_H * 0.9 - GRAPH_H * 0.05)

        poly = [(0, GRAPH_H)]
        for i, g in enumerate(pts):
            px_ = int(i / TRACE_LEN * SIM_W)
            py_ = gy(g)
            poly.append((px_, py_))
        poly.append((SIM_W, GRAPH_H))
        pygame.draw.polygon(s, (0, 80, 70), poly)
        for i in range(len(pts) - 1):
            x1 = int(i / TRACE_LEN * SIM_W)
            x2 = int((i + 1) / TRACE_LEN * SIM_W)
            pygame.draw.line(s, C_GRAPH_LINE,
                             (x1, gy(pts[i])), (x2, gy(pts[i + 1])), 2)

        # Axis labels
        s.blit(self.font_sm.render("Ionic Current (G/G₀)", True, C_ACCENT), (6, 4))
        s.blit(self.font_sm.render(f"G₀={BASELINE_G:.2f}", True, (80, 120, 100)), (6, 20))
        s.blit(self.font_sm.render(f"Now: {pts[-1]:.3f} nS", True, C_WHITE), (6, GRAPH_H - 20))

        # Translocation markers
        for evt in self.events[-5:]:
            if evt.dwell_time > 0:
                s.blit(self.font_sm.render("▼", True, C_RED), (SIM_W - 20, 4))

        self.screen.blit(s, (0, SIM_H))

    def _draw_panel(self):
        s = self.panel_surf
        s.fill(C_PANEL)

        # Title
        title = self.font_xl.render("NANOPORE SIM", True, C_ACCENT)
        s.blit(title, (20, 12))
        sub = self.font_sm.render("Langevin Dynamics · Bead-Spring Model", True, (80, 120, 130))
        s.blit(sub, (20, 38))
        pygame.draw.line(s, (40, 50, 70), (10, 58), (PANEL_W - 10, 58), 1)

        # Sliders (offset by SIM_W for panel local coords)
        ox = SIM_W
        for sl in [self.sl_voltage, self.sl_temp, self.sl_gamma]:
            local_rect = pygame.Rect(sl.rect.x - ox, sl.rect.y, sl.rect.width, sl.rect.height)
            pygame.draw.rect(s, C_SLIDER_BG, local_rect, border_radius=6)
            t = (sl.value - sl.vmin) / (sl.vmax - sl.vmin)
            fw = int(local_rect.width * t)
            fill_r = pygame.Rect(local_rect.x, local_rect.y, fw, local_rect.height)
            pygame.draw.rect(s, C_SLIDER_FG, fill_r, border_radius=6)
            pygame.draw.rect(s, C_ACCENT, local_rect, 1, border_radius=6)
            val_str = f"{sl.value:.2f}"
            lbl = self.font_md.render(f"{sl.label}: {val_str}", True, C_WHITE)
            s.blit(lbl, (local_rect.x, local_rect.y - 22))

        # Toggles
        for tg in [self.tg_noise, self.tg_voltage]:
            local_pos = (tg.pos[0] - ox, tg.pos[1])
            col = C_ACCENT if tg.state else C_SLIDER_BG
            r = pygame.Rect(local_pos[0], local_pos[1], 44, 22)
            pygame.draw.rect(s, col, r, border_radius=11)
            pygame.draw.rect(s, C_WHITE, r, 1, border_radius=11)
            cx2 = local_pos[0] + (28 if tg.state else 6)
            cy2 = local_pos[1] + 11
            pygame.draw.circle(s, C_WHITE, (cx2, cy2), 8)
            lbl = self.font_md.render(tg.label, True, C_WHITE)
            s.blit(lbl, (r.right + 10, r.y))

        # Divider
        pygame.draw.line(s, (40, 50, 70), (10, 390), (PANEL_W - 10, 390), 1)

        # Live stats
        y0 = 400
        stats = [
            ("Sim Time",       f"{self.sim_time:.1f} τ"),
            ("Translocations", f"{self.translocations}"),
            ("Beads in Pore",  f"{int(np.sum(self.chain.in_pore))}"),
            ("Conductance",    f"{self.trace[-1]:.3f} nS"),
        ]
        if self.dwell_times:
            stats.append(("Avg Dwell Time", f"{np.mean(self.dwell_times):.1f} τ"))
        if self.peak_drops:
            stats.append(("Avg ΔI/I₀", f"{np.mean(self.peak_drops):.3f}"))

        for i, (k, v) in enumerate(stats):
            k_lbl = self.font_sm.render(k + ":", True, (100, 130, 150))
            v_lbl = self.font_md.render(v, True, C_WHITE)
            s.blit(k_lbl, (20, y0 + i * 28))
            s.blit(v_lbl, (200, y0 + i * 28))

        # Divider
        y_div = y0 + len(stats) * 28 + 10
        pygame.draw.line(s, (40, 50, 70), (10, y_div), (PANEL_W - 10, y_div), 1)

        # Controls legend
        ctrl_y = y_div + 10
        controls = [
            ("SPACE",   "Pause / Resume"),
            ("R",       "Reset polymer"),
            ("S",       "Save CSV snapshot"),
            ("LMB drag","Tether & guide bead"),
        ]
        s.blit(self.font_sm.render("CONTROLS", True, C_ACCENT), (20, ctrl_y))
        for i, (key, desc) in enumerate(controls):
            k_l = self.font_sm.render(key, True, C_YELLOW)
            d_l = self.font_sm.render(desc, True, (140, 150, 160))
            s.blit(k_l, (20, ctrl_y + 22 + i * 22))
            s.blit(d_l, (120, ctrl_y + 22 + i * 22))

        # Physics equation
        eq_y = WIN_H - 100
        pygame.draw.line(s, (40, 50, 70), (10, eq_y - 8), (PANEL_W - 10, eq_y - 8), 1)
        eq1 = self.font_sm.render("γ·v = F_int + F_ext + ξ(t)", True, (80, 140, 180))
        eq2 = self.font_sm.render("ΔG ∝ Σ V_bead  (volume exclusion)", True, (80, 140, 180))
        eq3 = self.font_sm.render("γ(z): segmented pore friction", True, (80, 140, 180))
        s.blit(eq1, (20, eq_y))
        s.blit(eq2, (20, eq_y + 18))
        s.blit(eq3, (20, eq_y + 36))

        if self.paused:
            p_lbl = self.font_lg.render("⏸  PAUSED", True, C_YELLOW)
            s.blit(p_lbl, (PANEL_W // 2 - 50, WIN_H // 2))

        self.screen.blit(s, (SIM_W, 0))

    # ── event logic ─────────────────────────
    def _update_event_logic(self):
        n_in = int(np.sum(self.chain.in_pore))
        g    = self.chain.conductance()

        # Count beads on trans side (fully passed)
        trans_count = np.sum(self.chain.pos[:, 1] > MEM_Y + MEM_THICK + R_BEAD * 3)
        in_transit   = n_in > 0 or (0 < trans_count < N_BEADS)

        if in_transit and self.current_event is None:
            self.current_event = TranslocationEvent(start_time=self.sim_time)

        if self.current_event is not None:
            drop = (BASELINE_G - g) / BASELINE_G
            self.current_event.peak_drop = max(self.current_event.peak_drop, drop)

            # Event ends when all beads are on trans side
            if trans_count == N_BEADS:
                self.current_event.end_time = self.sim_time
                self.events.append(self.current_event)
                self.dwell_times.append(self.current_event.dwell_time)
                self.peak_drops.append(self.current_event.peak_drop)
                self.translocations += 1
                self.current_event = None

    # ── nearest bead to mouse ────────────────
    def _nearest_bead(self, mx, my) -> Optional[int]:
        best, best_i = 30.0, None
        for i in range(self.chain.n):
            d = np.linalg.norm(self.chain.pos[i] - [mx, my])
            if d < best:
                best, best_i = d, i
        return best_i

    # ── CSV export ───────────────────────────
    def _save_csv(self):
        path = self.csv_path
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_tau", "conductance_nS", "beads_in_pore"])
            w.writerows(self.csv_rows)
        print(f"[CSV] Saved {len(self.csv_rows)} rows → {path}")

    # ── main loop ────────────────────────────
    def run(self):
        step_counter = 0
        while self.running:
            self.clock.tick(FPS)

            # ── events ──
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

                # Sliders
                for sl in [self.sl_voltage, self.sl_temp, self.sl_gamma]:
                    sl.handle_event(event)

                # Toggles
                self.tg_noise.handle_event(event)
                self.tg_voltage.handle_event(event)

                # Keyboard
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    if event.key == pygame.K_r:
                        self.chain.reset()
                        self.trace = deque([BASELINE_G] * TRACE_LEN, maxlen=TRACE_LEN)
                        self.sim_time = 0.0
                        self.current_event = None
                    if event.key == pygame.K_s:
                        self._save_csv()

                # Mouse tether (only in sim area)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if mx < SIM_W and my < SIM_H:
                        bi = self._nearest_bead(mx, my)
                        if bi is not None:
                            self.chain.tethered_idx = bi
                            self.chain.tether_pos   = np.array([mx, my], dtype=float)
                            self.tethering = True

                if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self.tethering = False
                    self.chain.tethered_idx = None
                    self.chain.tether_pos   = None

                if event.type == pygame.MOUSEMOTION and self.tethering:
                    mx, my = event.pos
                    if mx < SIM_W:
                        self.chain.tether_pos = np.array([mx, my], dtype=float)

            # ── sync params ──
            self.params.voltage   = self.sl_voltage.value
            self.params.temp      = self.sl_temp.value
            self.params.gamma     = self.sl_gamma.value
            self.params.noise_on  = self.tg_noise.state
            self.params.voltage_on = self.tg_voltage.state

            # ── physics ──
            if not self.paused:
                self.chain.step()
                self.sim_time += DT

                g = self.chain.conductance()
                self.trace.append(g)
                self._update_event_logic()

                step_counter += 1
                if step_counter % 5 == 0:
                    self.csv_rows.append((
                        round(self.sim_time, 3),
                        round(g, 4),
                        int(np.sum(self.chain.in_pore))
                    ))

            # ── draw ──
            self.screen.fill(C_BG)
            self._draw_sim()
            self._draw_graph()
            self._draw_panel()

            # Divider lines
            pygame.draw.line(self.screen, (30, 40, 60),
                             (SIM_W, 0), (SIM_W, WIN_H), 2)
            pygame.draw.line(self.screen, (30, 40, 60),
                             (0, SIM_H), (SIM_W, SIM_H), 2)

            pygame.display.flip()

        # On exit: auto-save
        if self.csv_rows:
            self._save_csv()
        pygame.quit()
        sys.exit()


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = NanoporeApp()
    app.run()
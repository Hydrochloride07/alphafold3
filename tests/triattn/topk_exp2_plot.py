"""Minimal PNG curve plotting for experiment 2 (PIL only; no matplotlib)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

METHOD_COLORS = {
    'u': (31, 119, 180), 'renorm': (255, 127, 14), 'mean_comp': (44, 160, 44),
}
BG = (255, 255, 255)
FG = (20, 20, 20)
GRID = (220, 220, 220)


class Panel:
  def __init__(self, draw, box, title, xlabel, ylabel, ymax):
    self.draw = draw
    self.x0, self.y0, self.x1, self.y1 = box
    self.title = title
    self.xlabel = xlabel
    self.ylabel = ylabel
    self.ymax = ymax if ymax and ymax > 0 else 1.0

  def point(self, x, y):
    px = self.x0 + (self.x1 - self.x0) * x
    py = self.y1 - (self.y1 - self.y0) * min(max(y / self.ymax, 0.0), 1.0)
    return px, py

  def frame(self):
    d = self.draw
    d.rectangle([self.x0, self.y0, self.x1, self.y1], outline=FG)
    for frac in (0.25, 0.5, 0.75):
      y = self.y0 + (self.y1 - self.y0) * frac
      d.line([self.x0, y, self.x1, y], fill=GRID)
    for frac in (0, 0.25, 0.5, 0.75, 1):
      y = self.y1 - (self.y1 - self.y0) * frac
      d.text((self.x0 - 48, y - 5), f'{self.ymax * frac:.3g}', fill=FG)
    d.text((self.x0, self.y0 - 24), self.title, fill=FG)
    d.text(((self.x0 + self.x1) / 2 - 20, self.y1 + 16), self.xlabel, fill=FG)
    d.text((self.x0, self.y0 - 12), self.ylabel, fill=FG)


def draw_curve(panel, xs, ys, color):
  xs = list(xs)
  xmin, xmax = min(xs, default=0), max(xs, default=1)
  span = xmax - xmin or 1
  pts = [panel.point((x - xmin) / span, y) for x, y in zip(xs, ys)]
  for x in xs:
    px, _ = panel.point((x - xmin) / span, 0)
    panel.draw.text((px - 6, panel.y1 + 2), f'{x:g}', fill=FG)
  if len(pts) > 1:
    panel.draw.line(pts, fill=color, width=2)
  for px, py in pts:
    panel.draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)


def plot_curves(path, bin_rows, quality_rows, ks, methods):
  width, height = 1200, 760
  image = Image.new('RGB', (width, height), BG)
  draw = ImageDraw.Draw(image)
  # Panel A: P99 max_abs vs K per method (FP64 ideal, top epsilon bin), per input-agnostic
  by_key = {}
  for row in bin_rows:
    by_key[(row['variant'], row['k'], row['method'], row['eps_hi'])] = row
  top_bin = max(row['eps_hi'] for row in bin_rows)
  panel_a = Panel(draw, (70, 50, 560, 330),
                  'FP64 ideal, worst eps bin: P99 max|err| vs K',
                  'K', 'P99 max_abs', None)
  series = {}
  for method in methods:
    ys = []
    for k in ks:
      row = by_key.get(('fp64_ideal', k, method, top_bin))
      ys.append((row or {}).get('max_abs_p99') or 0.0)
    series[method] = ys
  ymax = max((max(v) for v in series.values()), default=1.0)
  panel_a.ymax = ymax or 1.0
  panel_a.frame()
  for method in methods:
    draw_curve(panel_a, ks, series[method], METHOD_COLORS[method])
  # Panel B: BF16 writeback P99
  panel_b = Panel(draw, (640, 50, 1130, 330),
                  'BF16 writeback, worst eps bin: P99 max|err| vs K',
                  'K', 'P99 max_abs', None)
  series = {}
  for method in methods:
    ys = []
    for k in ks:
      row = by_key.get(('bf16_writeback', k, method, top_bin))
      ys.append((row or {}).get('max_abs_p99') or 0.0)
    series[method] = ys
  ymax = max((max(v) for v in series.values()), default=1.0)
  panel_b.ymax = ymax or 1.0
  panel_b.frame()
  for method in methods:
    draw_curve(panel_b, ks, series[method], METHOD_COLORS[method])
  # Panel C: gate violations vs K (methods)
  panel_c = Panel(draw, (70, 430, 560, 700),
                  'Quality-bad rows with output errors (BF16 writeback)',
                  'K', 'rows', None)
  quality = {(row['variant'], row['k'], row['method']): row
             for row in quality_rows if row.get('quality_threshold') == '0.5'}
  series = {method: [(quality.get(('bf16_writeback', k, method)) or {}).get(
      'out_bad_either', 0) for k in ks] for method in methods}
  ymax = max((max(v) for v in series.values()), default=1.0)
  panel_c.ymax = ymax or 1.0
  panel_c.frame()
  for method in methods:
    draw_curve(panel_c, ks, series[method], METHOD_COLORS[method])
  # Panel D: quality-bad -> output-bad fraction
  panel_d = Panel(draw, (640, 430, 1130, 700),
                  'Quality-bad (eps>0.5) -> output-bad fraction',
                  'K', 'fraction', None)
  series = {method: [(quality.get(('bf16_writeback', k, method)) or {}).get(
      'frac_quality_bad_to_out_bad') or 0.0 for k in ks] for method in methods}
  ymax = max((max(v) for v in series.values()), default=1.0)
  panel_d.ymax = min(1.0, ymax) or 1.0
  panel_d.frame()
  for method in methods:
    draw_curve(panel_d, ks, series[method], METHOD_COLORS[method])
  # legend
  for index, method in enumerate(methods):
    y = 360 + index * 16
    draw.line([(70, y), (100, y)], fill=METHOD_COLORS[method], width=3)
    draw.text((105, y - 6), method, fill=FG)
  image.save(path)
  return path

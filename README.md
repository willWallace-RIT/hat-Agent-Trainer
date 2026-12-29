# Hat Orbit — Area Optimizer, Agent Trainer & Texture Generator

An interactive 13-edge hat monotile packing environment and self-play trainer that optimizes circular area coverage using unique per-tile colors, randomized non-deterministic openings, expansion zoom-outs, and chunked incremental compression.

## Included Files

- **Hat Orbit (HTML/Canvas app):** Single-file interactive game, headless CEM/ES agent trainer, 24-bit RGB ID buffer view, and standalone JS/JSON generator export.
- **`hat_orbit_trainer.py`:** Standalone Python 3 port (stdlib-only, optional NumPy fallback) that runs self-play episodes, mines empirical seam rules, and fits closed-form growth and compression formulas.
- **`model_report.md`:** Summary report generated from training runs.

## Key Features

- **Unique Per-Tile Coloring & ID Buffer:** Replaces combo clearing with golden-ratio HSL coloring per tile. Toggle **ID Buffer** (`I` in the web app) for exact 24-bit RGB integer tile-ID picking.
- **Non-Deterministic Openings:** Each reset, training rollout, and replay randomizes the root tile's yaw (`0..5`), chirality (`flip`), inner-ring offset (up to `28px`), and hue phase offset, with an optional seed field.
- **Stochastic Policy Sampling:** Combines top-K softmax temperature sampling with epsilon-greedy exploration across valid `FIT` candidates:

  $$P(c) = (1 - \varepsilon)\,\text{softmax}\!\left(\frac{U(c)}{\tau}\right) + \frac{\varepsilon}{K}$$

- **Expansion Thresholds & Chunked Storage:** Crossing the ring fill-density threshold expands the boundary circle, zooms the camera out, and freezes settled inner rings into compact `ChunkStore` records while newly placed tiles live in a delta buffer.

## Quick Start (Python Trainer)

Run an 8-episode smoke test or scale up to larger sweeps:

```bash
# Quick smoke test
python3 hat_orbit_trainer.py --episodes 8 --max-tiles 25 --temp 0.35 --out-dir ./hat_orbit_out

# Larger sweep
python3 hat_orbit_trainer.py --episodes 50 --max-tiles 35 --temp 0.35 --out-dir ./hat_orbit_out
```
### optimally this may give a rotation for chiral iteration which allows a hat based linked list to be iteratable and indexable by int and RGB code while also traversable through possible adjoined sides.
![rotarygif](https://github.com/willWallace-RIT/hat-Agent-Trainer/blob/main/rotary.gif)

this leads to this kind of class/array/tree/linked list data structure
[hatnode.js](https://github.com/willWallace-RIT/hatNode.js)

this is the original game prototype:
[hatris](https://linkowski.itch.io/hatris)

# ParValue Design System

Institutional Fixed-Income Workstation (`OPERATE` surface).

## Color Tokens (`:root`)
- `--bg-canvas: #F5F4F0` (warm stone paper; never `#FFFFFF`)
- `--bg-surface: #FAF9F6` (rail / table header surface)
- `--bg-diff: #FEF3C7` (amber highlight for convention-changed cash-flow rows)
- `--ink-primary: #18181B` (deep charcoal; `16.1:1` contrast on canvas)
- `--ink-secondary: #52525B` (muted slate; `6.8:1` contrast on canvas)
- `--border-hairline: #D6D3CD` (`1px solid` hairline dividers)
- `--accent-primary: #1E3A5F` (institutional slate-navy)
- `--status-pass: #166534` (QuantLib parity `PASS`)
- `--status-warn: #92400E` (partial / under-subscribed auction)
- `--status-error: #991B1B` (validation / solver error)

## Typography & Geometry
- `--font-sans: "IBM Plex Sans", "Segoe UI", sans-serif`
- `--font-mono: "IBM Plex Mono", ui-monospace, monospace`
- All numeric cells, prices, yields, dates, and basis points use `font-variant-numeric: tabular-nums`.
- Maximum corner radius: `2px` (`--radius-sharp: 2px`).
- Browser surfaces: `:focus-visible { outline: 2px solid #1E3A5F; outline-offset: 1px; }`, visible `<label>` above every input.

## Strict Exclusions (Enforced by `tests/test_api_and_ui.py`)
- Zero pure `#FFFFFF` backgrounds, purple/black themes, gradients, drop shadows, or `backdrop-filter`.
- Zero hover animations, keyframe animations, skeleton loaders, radial orbs, dot grids, or animated arrows.
- Zero emojis, Lucide/sparkle icons, checkmark bullets, em dashes (`—`) in UI copy, `Inter`/`Geist`/`Space Grotesk`.
- Zero 3-column feature cards, bento grids, fake testimonials, pricing tiers, or terminal-window chrome.
- Offline-first: vendored `echarts.min.js` in `src/parvalue/static/` (no external CDN).

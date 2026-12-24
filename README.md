# Merry Christmas ASCII 🎄 — `nerd.dev`

Procedural 3D ASCII Christmas Tree video engine written in Python (`merry_chrismas.py`), rendering silky-smooth **60 fps** animations with falling winter snow, a rotating perspective snowfield, bottom-to-top pine growth with a white birth-flash wavefront, spiraling gold tinsel garland, 34 glossy baubles, 170 twinkling fairy lights, 6 wrapped presents with ribbons & bows, a bursting five-pointed golden star with animated rays, and a shimmering `M E R R Y   C H R I S T M A S   2 0 2 6` banner.

## Included Videos (60 fps)

- **`merry_chrismas_60fps.mp4`** — `1080×1296` @ 60 fps (20.0s), standalone 3D ASCII Christmas tree with live telemetry HUD (`t`, `rotation`, `lights`, `letters`) and `nerd.dev` branding.
- **`merry_chrismas_code_60fps.mp4`** — `1080×1920` (9:16) @ 60 fps (20.0s), split-screen edition pairing the 3D ASCII tree with a minimalist live-typing code pane that types and highlights each running line of `merry_chrismas.py` in real-time sync with the animation.

## Usage

### Requirements
- Python 3.10+
- `ffmpeg` on `PATH`
- Python packages:
  ```bash
  pip install -r requirements.txt
  ```

### Render Both 60 fps Videos
```bash
python3 merry_chrismas.py --mode both --fps 60
```

### Render a Single Mode
```bash
# Tree-only (1080x1296 @ 60 fps)
python3 merry_chrismas.py --mode tree --fps 60

# Split-screen with live-typing & active-line highlight (1080x1920 @ 60 fps)
python3 merry_chrismas.py --mode split --fps 60
```

## Animation Timeline
| Time | Stage |
|---|---|
| `0.08s – 0.78s` | Rotating perspective snowy ground fades in under drifting snow |
| `1.00s – 6.00s` | Trunk, inner pine core, and 24 whorls of snow-dusted branches grow upward |
| `6.30s – 8.35s` | 3.6-turn gold tinsel garland spirals up in drooping swags |
| `7.55s – 9.65s` | 34 glossy red & gold baubles pop in |
| `8.15s – 11.40s` | 170 warm twinkling fairy lights ignite across branch tips |
| `9.55s – 11.50s` | 6 wrapped presents with crossed ribbons & 2-loop bows pop in |
| `11.65s` | 5-pointed star bursts white with animated rays and settles to gold |
| `13.00s – 20.00s` | `M E R R Y   C H R I S T M A S   2 0 2 6` types out and shimmers |

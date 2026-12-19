# Black Hole Orbiter

**Unity renderer for a Kerr–Schild general-relativity particle simulation**

Line-by-line C# port of `BlackHoleOrbiter.py` (Erik Jorgensen, 17 December 2026), plus an optional null-geodesic raytrace overlay for black-hole horizons.

Unity is **only the camera and the spheres**. It is not the physics engine. There are no Rigidbodies, no colliders driving motion, and no `FixedUpdate` integrator. One call of the ported engine runs per frame (60 Hz cap). Everything you see is a **view event** constructed by the engine, never raw particle coordinates.

---

## Features

- Full Kerr–Schild relativistic particle engine (retarded times, frame sandwich, Christoffel acceleration)
- Optional Newtonian mode, gravity off, and classical (non-quantum) mode
- Bohmian / osmotic paths + Nelson noise when Quantum is enabled
- Barnes–Hut octree for the multi-body force
- Plunge-and-merge with ghost worldlines so light from before a merger is preserved
- Adaptive step size, cache rebase that keeps the observer at the origin
- Five built-in demo scenes (2-body, single large hole, cube, domain test, 500-body cloud)
- Optional GR raytrace overlay (up to 4 heaviest sources) using a closed-form Kerr–Schild geodesic shader
- Editor menu items for one-click camera and raytrace setup
- Works with Built-in, URP, and HDRP (raytrace path auto-detects HDRP Custom Pass)

---

## Requirements

| Item | Value |
|------|--------|
| Unity | 2021.2 or newer (2022 LTS or Unity 6 recommended) |
| API Compatibility | **.NET Standard 2.1** (required for `System.Numerics.Complex`) |
| Input | **Input Manager** or **Both** (the driver uses `UnityEngine.Input`) |
| Render pipeline | Built-in, URP, or HDRP |

---

## Installation

1. Copy the entire `BlackHoleOrbiter` folder into your project’s `Assets` folder.
2. Ensure **Project Settings → Player → Api Compatibility Level** is **.NET Standard 2.1**.
3. Set **Project Settings → Player → Active Input Handling** to **Input Manager** or **Both**.

The package contains its own assembly definitions (`BlackHoleOrbiter.asmdef` and the Editor asmdef), so it does not pollute the global namespace.

---

## Quick Start

1. Menu: **Black Hole Orbiter → Create Viewer Camera**  
   (or manually add the **Black Hole Orbiter Driver** component to any Camera).
2. (Optional) Select that camera and choose **Black Hole Orbiter → Add GR Raytrace To Selected Camera**.
3. Press Play. Scene 1 loads automatically.
4. Leave **Sphere Prefab** empty to use Unity’s built-in sphere.  
   Built-in spheres have mesh radius 0.5, so the driver sets `localScale = 2 × mass`.  
   If you supply a prefab, set **Sphere Mesh Radius** to that mesh’s radius at scale 1. Colliders and rigidbodies on the prefab are stripped.

A black background + unlit material is used when no prefab is assigned so proper-time brightness is visible.

---

## Inspector Toggles (Driver)

These are copied into the engine flags every frame. Changing them mid-flight is identical to editing the corresponding Python globals.

| Field | Python global | Off means |
|-------|---------------|-----------|
| Relativity | `Relativity` | Newtonian integrator, no retarded view, no cache rebase |
| Gravity | `Gravity` | No Christoffel / Newtonian acceleration |
| Quantum | `Quantum` | No wave-function kick and no Nelson noise |

**Renderer**
- **Sphere Prefab** – optional mesh. Empty = built-in sphere.
- **Sphere Mesh Radius** – mesh radius at localScale 1 (default 0.5).

**GR Raytrace** (when the component is present)
- **Gr Image** – master on/off for the overlay (also toggled by F2).
- **Resolution Scale** – render resolution relative to the camera (default 0.5).
- **Max Steps** – Euler steps per ray (default 64).
- **Mode** – 0 = white horizon, 1 = photon tint, 2 = step count (also cycled by F3).
- **Finder Every / Finder Rays / Finder Steps** – how often and how thoroughly the CPU surface-radius finder runs. Set `Finder Every` to 0 to disable it.

---

## Controls

Held keys repeat every frame. Nothing is scaled by `Time.deltaTime`.

| Key | Action |
|-----|--------|
| W / S | Boost forward / back (body Y, which starts as world +Z) |
| A / D | Boost left / right |
| Space / Shift | Boost up / down |
| Arrow keys, Q / E | Angular velocity |
| T / G | Time scale up / down by one semitone (`2^(±1/12)`), including `dλ` |
| Y / H | Boost strength up / down by one semitone |
| U / J | Observer mass up / down by one semitone |
| F1 | Scene menu. Type a number, Enter loads, Esc cancels, Backspace erases |
| F2 | Toggle GR raytrace overlay (SR spheres only when off) |
| F3 | Cycle raytrace tint (white horizon / photon tint / step count) |

If two opposite scale keys are held, the second one wins (`G` over `T`, `H` over `Y`, `J` over `U`), matching the original Python order.

---

## Built-in Scenes

| # | Builder | Contents | dλ |
|---|---------|----------|----|
| 1 | `run_example` | Two orbiters + observer `p3` | 10 |
| 2 | `run_blackhole_demo` | Mass-100 hole + infalling observer | 1 |
| 3 | `run_cube_demo` | 8 corners of a cube, observer far on −Z | 100 |
| 4 | `domain_test` | Three-body domain test | 1 |
| 5 | `test5` | 500 random bodies | 10 |

Scene 5 with all three toggles on is the heavy path. The original notes ran the 500-body cloud with relativity only.

`ResetScale` is ported but is **not** called by the frame loop (the Python `Update` never called it either).

---

## GR Raytrace Overlay

The raytrace is an optional second component that reads the driver’s particle list, ghosts, observer, and camera basis. It never writes them. The driver still owns the step, mergers, rebase, and the SR spheres.

**Setup**
1. Camera already has **Black Hole Orbiter Driver**.
2. Menu: **Black Hole Orbiter → Add GR Raytrace To Selected Camera**.
3. Press Play.  
   - On HDRP the component adds a Custom Pass Volume and draws after post-processing.  
   - A camera-child `GR Blit Quad` (HDRP/Unlit or equivalent) is the fallback for other pipelines.  
   - A status line in the top-left of the Game view indicates which path is live.

**What the shader does**
- Closed-form Kerr–Schild derivatives (same as the particle engine).
- Lowered null tangent, Euler step + Minkowski-null reset.
- Analytic horizon radius only *starts* the plunge; a pixel is marked hit only when subsequent steps converge onto the surface found by `GRSandwich.FindSurfaceRadius`.
- Up to the four heaviest sources are raytraced. Ghosts remain in the bank until their death time so pre-merger light is preserved.
- Scene 5 still draws every body as an SR sphere.

**Cost**
The surface finder is a few dozen CPU sandwiches and runs only when the cast changes or every `finderEvery` frames. Resolution scale 0.5 and 48–64 steps is a good default; raise both on a desktop GPU.

---

## What “exact port” means

Control flow, index placement, Kerr–Schild derivatives, the frame sandwich, Barnes–Hut (`BHResolution = 1`, `BHTheta = 0.5`), adaptive `dλ`, the Newtonian double-step of the observer, plunge-and-merge, and cache rebase match the Python file, including its quirks:

- The observer is integrated once, then everyone else catches the observer’s coordinate time. With relativity off, the observer is integrated again inside `advance_to_coord_time`.
- Merges always happen once the plunge loop finishes.
- Observer spin is overwritten every frame from the angular-velocity vector *after* any boost of the previous spin.
- View events are built *before* the rebase, and those arrays are what get drawn.

Float results are not bit-identical to CPython (`cosh`, `exp`, `atanh`, `Complex.Exp`, and the Box–Muller RNG differ). Deterministic scenes (1–4) should agree to roundoff, then slowly drift. Do not expect a hex dump of positions to match NumPy.

---

## Package Layout

```
BlackHoleOrbiter/
├── Editor/
│   ├── BlackHoleOrbiterSetup.cs      # Create Viewer Camera menu item
│   ├── GRRaytraceSetup.cs            # Add GR Raytrace menu item
│   └── *.asmdef
├── Materials/
│   ├── HorizonMat.mat
│   └── Black Hole.prefab
├── Scripts/
│   ├── BlackHoleOrbiterDriver.cs     # Camera driver, input, sphere pool
│   ├── Engine.cs                     # Steps, view, mergers, rebase
│   ├── OrbiterMath.cs                # Lorentz, Kerr–Schild, Christoffel
│   ├── Particle.cs                   # Particle, retarded bisection, ViewEvent
│   ├── TrajectoryCache.cs            # Columnar worldline cache
│   ├── BarnesHut.cs                  # Octree + cell monopoles
│   ├── Scenes.cs                     # Built-in scene builders
│   ├── GRRaytraceRenderer.cs         # Overlay component
│   ├── GRSandwich.cs                 # Surface-radius finder
│   └── BlackHoleOrbiter.asmdef
├── Shaders/
│   ├── GRGeodesic.shader             # Main null-geodesic shader
│   ├── GRPresent.shader              # Blit / present
│   └── GRFullscreen.shader
├── Universe.unity                    # Sample scene
└── README.md                         # This file
```

---

## Credits

- Original Python simulation: Erik Jorgensen (17 December 2026)
- Unity C# port, renderer, and GR raytrace: Erik Jorgensen (19 December 2026)

---

## Notes

- The observer is the camera GameObject. Rebasing pins it at the origin every frame.
- Sphere **world radius = mass**. The old pygame `540 * mass / distance` screen-space hack is not used.
- Relativity on: retarded events are boosted into the observer frame (`build_observer_view`).
- Relativity off: the same function simply reads current positions. The renderer still never reads particle coordinates directly.
- Unity world position is `(x4_obs[1], x4_obs[2], x4_obs[3])` with the camera at the origin looking down +Z.

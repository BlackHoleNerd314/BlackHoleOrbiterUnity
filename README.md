# Black Hole Orbiter — Unity renderer

Line-by-line C# port of `BlackHoleOrbiter.py` (Erik Jorgensen, 12/17/2026).

Unity is **only the camera and the spheres**. It is not the physics engine. There are no Rigidbodies, no colliders driving motion, and no `FixedUpdate` integrator. One call of the ported engine runs per frame, at a 60 Hz cap, the same way `clock.tick(60)` did.

The observer is the camera GameObject. Rebasing pins it at the origin every frame. Everything you see is a **view event**:

- Relativity on: retarded events, then boosted into the observer frame (`build_observer_view`).
- Relativity off: the same function, which in that domain reads current positions. The renderer still does not read particle coordinates itself.
- The camera basis `R0` is applied to `x4_obs`. Unity world position is `(x4[1], x4[2], x4[3])` with the camera at the origin looking down +Z.
- Sphere **world radius = mass**. The pygame circles grew as `540 * mass / distance` because that was a 2D projection hack. That formula is not used.

## Drop into Unity

1. Unity 2021.2 or newer (2022 LTS or Unity 6). **Api Compatibility Level: .NET Standard 2.1** (needed for `System.Numerics.Complex`).
2. **Active Input Handling: Input Manager**, or **Both**. The driver uses `UnityEngine.Input`.
3. Copy the `Assets/BlackHoleOrbiter` folder into your project's `Assets` folder.
4. Menu: **Black Hole Orbiter → Create Viewer Camera**. Or add `Black Hole Orbiter Driver` to a Camera.
5. Press Play. Scene 1 loads. Leave **Sphere Prefab** empty to use Unity's built-in sphere.

Built-in Unity spheres have mesh radius **0.5**, so the driver sets `localScale = 2 * mass`. If you assign a prefab, set **Sphere Mesh Radius** to that mesh's radius at scale 1. Colliders and rigidbodies on the prefab are removed. The prefab's material is kept; the no-prefab path uses an unlit material so the proper-time brightness shows up on a black background.

## Inspector toggles

| Field | Python global | Off means |
|---|---|---|
| Relativity | `Relativity` | Newtonian integrator, no retarded view, no cache rebase |
| Gravity | `Gravity` | No Christoffel / Newtonian acceleration |
| Quantum | `Quantum` | No wave-function kick and no Nelson noise |

They are copied into the engine flags at the start of every frame. Changing them mid-flight is the same as editing the globals in the Python file.

## Controls

Same keys as the pygame loop. Held keys repeat every frame. Nothing is scaled by `Time.deltaTime`.

| Key | Effect |
|---|---|
| W / S | Boost forward / back (body Y, which starts as world +Z, into the screen) |
| A / D | Boost left / right |
| Space / Shift | Boost up / down |
| Arrow keys, Q / E | Angular velocity |
| T / G | Time scale up / down by one semitone (`2^(±1/12)`), including `dlambda` |
| Y / H | Boost strength up / down by one semitone |
| U / J | Observer mass up / down by one semitone |
| F1 | Scene menu. Enter loads, Esc cancels, Backspace erases |

If two opposite scale keys are held, the second one wins (`G` over `T`, `H` over `Y`, `J` over `U`), matching the Python `if` order.

## Scenes

| Number | Builder | Contents | dλ |
|---|---|---|---|
| 1 | `run_example` | Two orbiters and observer `p3` | 10 |
| 2 | `run_blackhole_demo` | Mass 100 hole and infalling observer | 1 |
| 3 | `run_cube_demo` | 8 corners of a cube, observer far on −Z | 100 |
| 4 | `domain_test` | Three-body domain test | 1 |
| 5 | `test5` | 500 random bodies | 10 |

Scene 5 with all three toggles on is the heavy path. The original notes ran the 500-body cloud with relativity only.

`ResetScale` is ported and is **not** called by the frame loop. The Python `Update` never called it either.

## What “exact” means here

Control flow, index placement, Kerr–Schild derivatives, the frame sandwich, Barnes–Hut (`BHResolution = 1`, `BHTheta = 0.5`), adaptive `dlambda`, the Newtonian double-step of the observer, plunge-and-merge, and cache rebase match the Python file, including the quirks:

- The observer is integrated once, then everyone else catches the observer's coordinate time. With relativity off, the observer is integrated again inside `advance_to_coord_time`.
- Merges always happen once the plunge loop finishes. The `if not singularity_hit: singularity_hit = True` no-op is preserved.
- Observer spin is overwritten every frame from the angular-velocity vector **after** any boost of the previous spin.
- View events are built **before** the rebase, and those arrays are what get drawn.

Float results are not bit-identical to CPython. `cosh`, `exp`, `atanh`, and `Complex.Exp` come from the runtime math library, and `np.random.normal` is Box–Muller on `System.Random` (scenes 1–4 do not use it; scene 5 does). Deterministic scenes should agree to roundoff, then drift as those ulps accumulate. Do not expect a hex dump of positions to match NumPy.

## Scripts

| File | Python |
|---|---|
| `OrbiterMath.cs` | flags, Lorentz, Kerr–Schild, Christoffel |
| `TrajectoryCache.cs` | columnar worldline cache |
| `Particle.cs` | `Particle`, retarded bisection, `ViewEvent` |
| `BarnesHut.cs` | octree and cell monopoles |
| `Engine.cs` | quantum, steps, view, mergers, rebase |
| `Scenes.cs` | scenes 1–5 |
| `BlackHoleOrbiterDriver.cs` | `Start` / `Update` / scene menu, Unity camera |

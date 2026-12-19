# Black Hole Sky — GR raytrace (step 6)

Add these files next to the existing orbiter. Do not replace the eight scripts
(`BarnesHut`, `BlackHoleOrbiterDriver`, `Engine`, `OrbiterMath`, `Particle`,
`Scenes`, `TrajectoryCache`, `BlackHoleOrbiterSetup`).

```
Assets/BlackHoleOrbiter/
  Shaders/GRGeodesic.shader
  Shaders/GRPresent.shader
  Scripts/GRSandwich.cs
  Scripts/GRRaytraceRenderer.cs
  Editor/GRRaytraceSetup.cs
```

The existing asmdef already covers `Scripts/` and `Editor/`. No other file changes.

## Hook

1. Select the camera that has **Black Hole Orbiter Driver**.
2. Menu: **Black Hole Orbiter → Add GR Raytrace To Selected Camera**.
3. Press Play. On HDRP the component adds a Custom Pass Volume and draws the raytrace after post-processing. A camera-child `GR Blit Quad` is the fallback, using `HDRP/Unlit`.
   A status line in the top-left of the Game view says which path is live.
   Red means the driver fields were empty. Dark blue means rays ran and did not converge. Bright is a horizon.
   `OnRenderImage` is not used. HDRP never calls it.

F2 hides the overlay. F3 cycles the raytrace tint.

`GRRaytraceRenderer` runs after the driver (`DefaultExecutionOrder 100`). It
reads `particles`, `ghosts`, `observer`, and `R0` and never writes them. The
driver still owns the step, the mergers, the rebase, and the SR spheres.

## What changed in the shader

The Python `gr_geodesic.frag` summed the right sandwich, then decided a hit
with one sample of `r <= (1+eps) r+` and a finite-difference Christoffel. After
a merger that test speckles:

- Gauss-Jordan on `g_μν` is singular on the horizon. The Kerr-Schild inverse
  `η − H ℓ ℓ` is not. Those failed inverses are isolated bad pixels.
- A `1e-4` central difference of `g` changes sign across the photon sphere.
- `normalize` of a spin that cancels in the merge is NaN.
- A worldline that ends at the merger was still interpolated, so neighbouring
  rays read different remnants.
- One coarse step landing inside `r+` was enough to paint white. The next
  pixel, one step short, stayed black. That is the cow pattern. It is not
  ringdown. Ringdown is the acceleration the sandwich already applies, to all
  orders, because every source including the remnant and the ghosts contributes
  a retarded kick. Peters checks the inspiral. This image is where that same
  kick bends null rays after the plunge.

The corrected pass:

1. Closed-form `KsDerivatives`, same as `KerrSchild` in the orbiter.
2. Lowered tangent `(k⁰, −k¹, −k², −k³)`, same index placement as `Engine.KerrPair`.
3. Euler step and Minkowski-null reset, same update rule as the particles.
4. Analytic `r+` (and `2M`) only starts the plunge, the way the merger check
   only starts the plunge. `GRSandwich.FindSurfaceRadius` integrates that
   plunge with the summed sandwich and stores the radius where it converges.
5. A pixel hits only when later steps converge onto that surface (two stable
   samples, or a turning point). A single crossing does not.

The four heaviest holes are raytraced. Scene 5 still draws every body as an SR
sphere. Ghosts stay in the bank until their death time, so light from before
the merger does not jump onto the remnant.

## Keys

| Key | Effect |
|---|---|
| F2 | Toggle the GR image. Off is the SR spheres alone. |
| F3 | White horizon / photon tint / step count. |

## Cost

The finder is a few dozen CPU sandwiches, not a per-pixel cost, and it runs
when the cast changes and every `finderEvery` frames. Set `finderEvery` to 0
to skip it. The shader then uses `2M` only as the plunge trigger and still
requires convergence, so the speckle stays gone.

Resolution scale `0.5` and `48` steps is the default. Raise them on a desktop
GPU. Four sources times a closed-form Christoffel per step is the heavy part.

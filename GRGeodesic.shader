// GR geodesic raytracer for Black Hole Sky.
// Drop-in fragment pass. Does not replace the orbiter scripts.
//
// The Minkowski view (existing spheres) is the SR image. This pass is the GR
// image: past-directed null rays, one Euler step of the same Kerr-Schild
// sandwich the integrator uses (retarded state, boost, spin to +Z, closed-form
// Christoffels, lowered tangent, un-rotate, un-boost, sum).
//
// Cow-spot fix (pixels that failed to converge just after a merger):
//   * Analytic KS inverse. Gauss-Jordan on g_mu_nu is singular on the horizon
//     even though g^mu_nu = eta - H l l is finite. That was a NaN source.
//   * Closed-form partial g, the engine's KsDerivatives. The old 1e-4 finite
//     difference flips sign across the photon sphere and speckles the image.
//   * No normalize() of a vanishing spin. Opposite spins cancel in a merge and
//     normalize(0) is NaN, which paints isolated pixels.
//   * Retarded bisection matches the engine: if the bracket has no root, take
//     the nearer endpoint. A fake midpoint after a worldline is truncated is
//     a discontinuous source position from pixel to pixel.
//   * Birth and death windows. A ghost and its remnant are not one interpolated
//     worldline.
//   * Analytic r+ (or the CPU finder's converged radius) only STARTS the plunge,
//     the way 2M only starts a merger. A pixel is a hit only after the refined
//     steps converge onto that surface. One sample crossing the threshold is
//     not a hit, so the ringdown speckle goes away.
//   * The null tangent is put back on the Minkowski cone every step.
//
Shader "BlackHoleOrbiter/GRGeodesic"
{
    Properties
    {
        _MainTex ("SR", 2D) = "black" {}
    }
    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass
        {
            Name "RAYTRACE"
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment fragRay
            #pragma target 3.5
            #include "UnityCG.cginc"

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            v2f vert(appdata_img v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord;
                return o;
            }

            sampler2D _Bank;
            float _NT;
            float _S;
            float _Mass0, _Mass1, _Mass2, _Mass3;
            float _RSurf0, _RSurf1, _RSurf2, _RSurf3;
            float4 _Win0, _Win1, _Win2, _Win3;
            float4 _Life0, _Life1, _Life2, _Life3;
            float _MaxSteps;
            float _HFrac, _HMin, _HMax;
            float _Fov;
            float4 _Res;
            float _TFloor;
            float _Mode;

            float MassOf(int s)
            {
                if (s == 1) return _Mass1;
                if (s == 2) return _Mass2;
                if (s == 3) return _Mass3;
                return _Mass0;
            }
            float RSurfOf(int s)
            {
                if (s == 1) return _RSurf1;
                if (s == 2) return _RSurf2;
                if (s == 3) return _RSurf3;
                return _RSurf0;
            }
            float4 WinOf(int s)
            {
                if (s == 1) return _Win1;
                if (s == 2) return _Win2;
                if (s == 3) return _Win3;
                return _Win0;
            }
            float4 LifeOf(int s)
            {
                if (s == 1) return _Life1;
                if (s == 2) return _Life2;
                if (s == 3) return _Life3;
                return _Life0;
            }

            float4 Bank(int s, int j, int field)
            {
                float u = (j + 0.5) / max(_NT, 1.0);
                float v = (s * 3 + field + 0.5) / 12.0;
                return tex2Dlod(_Bank, float4(u, v, 0, 0));
            }

            float4 Boost4(float4 v, float3 beta, float gamma)
            {
                float b2 = dot(beta, beta);
                float vpar = dot(v.yzw, beta);
                float s = b2 > 1e-20 ? (gamma - 1.0) * vpar / b2 : 0.0;
                return float4(gamma * (v.x + vpar), v.yzw + s * beta + gamma * v.x * beta);
            }

            float3 RotateRodrigues(float3 v, float3 khat, float th)
            {
                float s = sin(th);
                float c = cos(th);
                return v * c + cross(khat, v) * s + khat * dot(khat, v) * (1.0 - c);
            }

            float KsR(float a, float3 p)
            {
                float R2 = dot(p, p);
                float Ra = R2 - a * a;
                float b3 = sqrt(Ra * Ra + 4.0 * a * a * p.z * p.z);
                float r2 = (Ra + b3) * 0.5;
                return sqrt(max(r2, 0.0));
            }

            float RPlus(float m, float a)
            {
                float disc = m * m - a * a;
                return disc > 0.0 ? m + sqrt(disc) : 0.0;
            }

            // Closed form of KerrSchild.KsDerivatives. L0 = +1.
            void KsGeom(float m, float a, float3 p,
                out float r, out float H, out float4 L,
                out float3 dH, out float4 dLx, out float4 dLy, out float4 dLz)
            {
                float R2 = dot(p, p);
                float Ra = R2 - a * a;
                float b3 = sqrt(Ra * Ra + 4.0 * a * a * p.z * p.z);
                float r2 = (Ra + b3) * 0.5;
                r = sqrt(max(r2, 0.0));
                float denomH = r * r * r * r + a * a * p.z * p.z;
                H = denomH < 1e-30 ? 0.0 : 2.0 * m * r * r * r / denomH;
                float Q = r * r + a * a;
                L = float4(1.0, 0.0, 0.0, 0.0);
                if (Q > 1e-30)
                {
                    L.y = (r * p.x + a * p.y) / Q;
                    L.z = (r * p.y - a * p.x) / Q;
                }
                if (r > 1e-30)
                    L.w = p.z / r;
                dH = float3(0, 0, 0);
                dLx = float4(0, 0, 0, 0);
                dLy = float4(0, 0, 0, 0);
                dLz = float4(0, 0, 0, 0);
                if (r < 1e-30 || b3 < 1e-30)
                    return;
                float cxy = 1.0 + Ra / b3;
                float cz = 1.0 + (Ra + 2.0 * a * a) / b3;
                float s = 0.5 / r;
                float drx = p.x * cxy * s;
                float dry = p.y * cxy * s;
                float drz = p.z * cz * s;
                float3 dr = float3(drx, dry, drz);
                if (denomH >= 1e-30)
                {
                    float r3 = r * r * r;
                    float N = 2.0 * m * r3;
                    dH.x = (6.0 * m * r * r * drx * denomH - N * (4.0 * r3 * drx)) / (denomH * denomH);
                    dH.y = (6.0 * m * r * r * dry * denomH - N * (4.0 * r3 * dry)) / (denomH * denomH);
                    float dDz = 4.0 * r3 * drz + 2.0 * a * a * p.z;
                    dH.z = (6.0 * m * r * r * drz * denomH - N * dDz) / (denomH * denomH);
                }
                if (Q > 1e-30)
                {
                    float num1 = r * p.x + a * p.y;
                    float num2 = r * p.y - a * p.x;
                    float3 dnum1 = float3(drx * p.x + r, dry * p.x + a, drz * p.x);
                    float3 dnum2 = float3(drx * p.y - a, dry * p.y + r, drz * p.y);
                    float QQ = Q * Q;
                    float dQ0 = 2.0 * r * dr.x;
                    float dQ1 = 2.0 * r * dr.y;
                    float dQ2 = 2.0 * r * dr.z;
                    dLx.y = (dnum1.x * Q - num1 * dQ0) / QQ;
                    dLx.z = (dnum2.x * Q - num2 * dQ0) / QQ;
                    dLy.y = (dnum1.y * Q - num1 * dQ1) / QQ;
                    dLy.z = (dnum2.y * Q - num2 * dQ1) / QQ;
                    dLz.y = (dnum1.z * Q - num1 * dQ2) / QQ;
                    dLz.z = (dnum2.z * Q - num2 * dQ2) / QQ;
                }
                if (r > 1e-30)
                {
                    float r2i = 1.0 / (r * r);
                    dLx.w = -p.z * drx * r2i;
                    dLy.w = -p.z * dry * r2i;
                    dLz.w = (r - p.z * drz) * r2i;
                }
            }

            float Comp4(float4 v, int i)
            {
                if (i == 1) return v.y;
                if (i == 2) return v.z;
                if (i == 3) return v.w;
                return v.x;
            }

            float Dg(int c, int mu, int nu, float H, float4 L, float3 dH, float4 dLx, float4 dLy, float4 dLz)
            {
                if (c == 0)
                    return 0.0;
                float dHv = c == 1 ? dH.x : (c == 2 ? dH.y : dH.z);
                float4 dL = c == 1 ? dLx : (c == 2 ? dLy : dLz);
                return dHv * Comp4(L, mu) * Comp4(L, nu)
                    + H * (Comp4(dL, mu) * Comp4(L, nu) + Comp4(L, mu) * Comp4(dL, nu));
            }

            float Ginv(int m, int n, float H, float4 lup)
            {
                float eta = (m == n) ? ((m == 0) ? -1.0 : 1.0) : 0.0;
                return eta - H * Comp4(lup, m) * Comp4(lup, n);
            }

            // dk^m = -Gamma^m_ab q^a q^b, q = (k0, -k1, -k2, -k3), engine index placement.
            float4 GeodesicKick(float m, float a, float3 d, float4 kChart)
            {
                float r, H;
                float4 L, dLx, dLy, dLz;
                float3 dH;
                KsGeom(m, a, d, r, H, L, dH, dLx, dLy, dLz);
                float4 lup = float4(-L.x, L.y, L.z, L.w);
                float4 q = float4(kChart.x, -kChart.y, -kChart.z, -kChart.w);
                float4 dk = float4(0, 0, 0, 0);
                [loop]
                for (int mm = 0; mm < 4; mm++)
                {
                    float sum = 0.0;
                    [loop]
                    for (int aa = 0; aa < 4; aa++)
                    {
                        [loop]
                        for (int bb = 0; bb < 4; bb++)
                        {
                            float g = 0.0;
                            [loop]
                            for (int n = 0; n < 4; n++)
                            {
                                float term = Dg(aa, n, bb, H, L, dH, dLx, dLy, dLz)
                                    + Dg(bb, n, aa, H, L, dH, dLx, dLy, dLz)
                                    - Dg(n, aa, bb, H, L, dH, dLx, dLy, dLz);
                                g += Ginv(mm, n, H, lup) * term;
                            }
                            sum += 0.5 * g * Comp4(q, aa) * Comp4(q, bb);
                        }
                    }
                    if (mm == 0) dk.x = -sum;
                    else if (mm == 1) dk.y = -sum;
                    else if (mm == 2) dk.z = -sum;
                    else dk.w = -sum;
                }
                return dk;
            }

            void SpinAxis(float4 jRest, out float3 khat, out float th, out float spinA)
            {
                float n2 = -jRest.x * jRest.x + dot(jRest.yzw, jRest.yzw);
                spinA = sqrt(max(n2, 0.0));
                float3 n = jRest.yzw;
                float kn = length(n);
                if (spinA < 1e-5 || kn < 1e-5)
                {
                    khat = float3(0, 0, 1);
                    th = 0.0;
                    return;
                }
                n /= kn;
                th = acos(clamp(n.z, -1.0, 1.0));
                float3 k = float3(n.y, -n.x, 0.0);
                float klen = length(k);
                if (th < 1e-5 || klen < 1e-5)
                {
                    khat = float3(0, 0, 1);
                    th = 0.0;
                    return;
                }
                khat = k / klen;
            }

            void SampleBank(int s, float t, out float4 p, out float4 u, out float4 j)
            {
                float4 win = WinOf(s);
                float span = max(win.y - win.x, 1e-8);
                float f = saturate((t - win.x) / span) * max(_NT - 1.0, 0.0);
                int nT = (int)_NT;
                int j0 = (int)floor(f);
                int last = nT - 2;
                if (last < 0) last = 0;
                if (j0 > last) j0 = last;
                if (j0 < 0) j0 = 0;
                float w = saturate(f - j0);
                int j1 = min(j0 + 1, nT - 1);
                p = lerp(Bank(s, j0, 0), Bank(s, j1, 0), w);
                u = lerp(Bank(s, j0, 1), Bank(s, j1, 1), w);
                j = lerp(Bank(s, j0, 2), Bank(s, j1, 2), w);
            }

            float Residual(int s, float4 x, float mid, out float4 p, out float4 u, out float4 j)
            {
                SampleBank(s, mid, p, u, j);
                return (x.x - mid) - length(x.yzw - p.yzw);
            }

            bool Retarded(int s, float4 x, out float4 p, out float4 u, out float4 j, out float tRet)
            {
                float4 win = WinOf(s);
                float4 life = LifeOf(s);
                float hi = min(x.x, win.y);
                float lo = min(win.x, hi);
                float4 pLo, uLo, jLo, pHi, uHi, jHi;
                float fLo = Residual(s, x, lo, pLo, uLo, jLo);
                float fHi = Residual(s, x, hi, pHi, uHi, jHi);
                if (fLo * fHi > 0.0)
                {
                    if (abs(fLo) < abs(fHi))
                    {
                        tRet = lo; p = pLo; u = uLo; j = jLo;
                    }
                    else
                    {
                        tRet = hi; p = pHi; u = uHi; j = jHi;
                    }
                }
                else
                {
                    for (int it = 0; it < 16; it++)
                    {
                        float mid = 0.5 * (lo + hi);
                        float4 pm, um, jm;
                        float fm = Residual(s, x, mid, pm, um, jm);
                        if (abs(fm) < 1e-4)
                        {
                            lo = mid;
                            hi = mid;
                            break;
                        }
                        if (fLo * fm <= 0.0)
                        {
                            hi = mid;
                            fHi = fm;
                        }
                        else
                        {
                            lo = mid;
                            fLo = fm;
                        }
                    }
                    tRet = 0.5 * (lo + hi);
                    SampleBank(s, tRet, p, u, j);
                }
                if (tRet < life.x - 1e-5 || tRet > life.y + 1e-6)
                    return false;
                if (MassOf(s) <= 0.0)
                    return false;
                return true;
            }

            void IntoChart(float4 v, float3 khat, float th, float3 beta, float gamma, out float4 o)
            {
                o = v;
                if (dot(abs(beta), float3(1, 1, 1)) > 1e-8)
                    o = Boost4(o, -beta, gamma);
                if (th > 1e-8)
                    o.yzw = RotateRodrigues(o.yzw, khat, th);
            }

            void OutOfChart(float4 v, float3 khat, float th, float3 beta, float gamma, out float4 o)
            {
                o = v;
                if (th > 1e-8)
                    o.yzw = RotateRodrigues(o.yzw, khat, -th);
                if (dot(abs(beta), float3(1, 1, 1)) > 1e-8)
                    o = Boost4(o, beta, gamma);
            }

            void SourceFrame(int s, float4 x, float4 p, float4 u, float4 j,
                out float3 d, out float spinA, out float3 khat, out float th, out float3 beta, out float gamma)
            {
                float u0 = max(abs(u.x), 1e-6);
                beta = u.yzw / u0;
                float b2 = min(dot(beta, beta), 0.999999);
                gamma = rsqrt(max(1.0 - b2, 1e-8));
                float4 dx0 = x - p;
                float4 dxB;
                float4 jIn;
                IntoChart(dx0, float3(0, 0, 1), 0.0, beta, gamma, dxB);
                IntoChart(j, float3(0, 0, 1), 0.0, beta, gamma, jIn);
                SpinAxis(jIn, khat, th, spinA);
                if (th > 1e-8)
                    d = RotateRodrigues(dxB.yzw, khat, th);
                else
                    d = dxB.yzw;
            }

            float4 AccelAt(float4 x, float4 k, out float rmin, out int nearS, out float nearR, out float nearTrig)
            {
                float4 acc = float4(0, 0, 0, 0);
                rmin = 1e20;
                nearS = -1;
                nearR = 1e20;
                nearTrig = 0.0;
                int S = (int)_S;
                [loop]
                for (int s = 0; s < 4; s++)
                {
                    if (s >= S)
                        break;
                    float4 p, u, j;
                    float tRet;
                    if (!Retarded(s, x, p, u, j, tRet))
                        continue;
                    float3 d, khat, beta;
                    float spinA, th, gamma;
                    SourceFrame(s, x, p, u, j, d, spinA, khat, th, beta, gamma);
                    float rr = KsR(spinA, d);
                    float trig = RSurfOf(s);
                    if (trig <= 0.0)
                        trig = max(RPlus(MassOf(s), spinA), 2.0 * MassOf(s));
                    if (rr < rmin)
                    {
                        rmin = rr;
                        nearS = s;
                        nearR = rr;
                        nearTrig = trig;
                    }
                    float4 kIn;
                    IntoChart(k, khat, th, beta, gamma, kIn);
                    float4 dk = GeodesicKick(MassOf(s), spinA, d, kIn);
                    float4 dkLab;
                    OutOfChart(dk, khat, th, beta, gamma, dkLab);
                    acc += dkLab;
                }
                return acc;
            }

            void RadiiAt(float4 x, out float rmin, out int nearS, out float nearR, out float nearTrig)
            {
                rmin = 1e20;
                nearS = -1;
                nearR = 1e20;
                nearTrig = 0.0;
                int S = (int)_S;
                [loop]
                for (int s = 0; s < 4; s++)
                {
                    if (s >= S)
                        break;
                    float4 p, u, j;
                    float tRet;
                    if (!Retarded(s, x, p, u, j, tRet))
                        continue;
                    float3 d, khat, beta;
                    float spinA, th, gamma;
                    SourceFrame(s, x, p, u, j, d, spinA, khat, th, beta, gamma);
                    float rr = KsR(spinA, d);
                    float trig = RSurfOf(s);
                    if (trig <= 0.0)
                        trig = max(RPlus(MassOf(s), spinA), 2.0 * MassOf(s));
                    if (rr < rmin)
                    {
                        rmin = rr;
                        nearS = s;
                        nearR = rr;
                        nearTrig = trig;
                    }
                }
            }

            void Renorm(inout float4 k)
            {
                float s2 = dot(k.yzw, k.yzw);
                if (s2 < 1e-16)
                    return;
                k.yzw *= abs(k.x) / sqrt(s2);
                if (k.x > 0.0)
                    k.x = -k.x;
            }

            float4 fragRay(v2f i) : SV_Target
            {
                float2 suv = i.uv * 2.0 - 1.0;
                float aspect = _Res.x / max(_Res.y, 1.0);
                float thCam = tan(0.5 * _Fov);
                float3 n = normalize(float3(0, 0, 1) + thCam * float3(suv.x * aspect, suv.y, 0));
                float4 k = float4(-1.0, n);
                Renorm(k);
                float4 x = float4(0, 0, 0, 0);

                int steps = 0;
                bool hit = false;
                int plungeS = -1;
                int stable = 0;
                float rPrev = 1e20;
                float zOut = 1.0;
                int maxSteps = (int)_MaxSteps;
                if (maxSteps < 1) maxSteps = 1;
                if (maxSteps > 96) maxSteps = 96;

                [loop]
                for (int step = 0; step < 96; step++)
                {
                    if (step >= maxSteps)
                        break;
                    steps = step;
                    float rmin, nearR, nearTrig;
                    int nearS;
                    float4 acc = AccelAt(x, k, rmin, nearS, nearR, nearTrig);
                    float h = clamp(_HFrac * max(rmin, 1e-3), _HMin, _HMax);
                    if (plungeS >= 0)
                        h = min(h, 0.25 * max(nearR, 1e-4));
                    float remain = (x.x - _TFloor) / max(-k.x, 1e-5);
                    h = min(h, max(remain, 1e-5));
                    h = max(h, 1e-5);

                    x += h * k;
                    k += h * acc;
                    Renorm(k);

                    float rmin2, nearR2, nearTrig2;
                    int nearS2;
                    RadiiAt(x, rmin2, nearS2, nearR2, nearTrig2);

                    if (nearS2 >= 0 && nearR2 <= nearTrig2 * 1.02 && nearTrig2 > 1e-5)
                    {
                        if (plungeS != nearS2)
                        {
                            plungeS = nearS2;
                            stable = 0;
                        }
                        float scale = max(nearTrig2, 1e-3);
                        if (abs(nearR2 - rPrev) < 0.02 * scale)
                            stable++;
                        else
                            stable = 0;
                        bool turned = nearR2 > rPrev && rPrev <= scale * 1.05 && rPrev < 1e10;
                        if (stable >= 2 || turned)
                        {
                            hit = true;
                            zOut = clamp(0.35 + 0.65 * saturate(nearR2 / scale), 0.2, 1.4);
                            break;
                        }
                    }
                    else if (plungeS >= 0 && nearS2 != plungeS)
                    {
                        stable = 0;
                    }
                    rPrev = nearR2;
                    if (x.x <= _TFloor + 1e-4)
                        break;
                }

                // Ran out of steps while already inside the surface and tightening.
                if (!hit && plungeS >= 0 && stable >= 1)
                    hit = true;

                float3 rgb;
                if (_S < 0.5)
                    rgb = float3(0.55, 0.06, 0.06);          // no sources uploaded
                else if (!hit)
                    rgb = float3(0.02, 0.03, 0.07);          // ray ran, did not converge
                else if (_Mode < 0.5)
                    rgb = float3(1, 1, 1);
                else if (_Mode < 1.5)
                {
                    float3 cold = float3(0.72, 0.82, 1.0);
                    float3 hot = float3(1.0, 0.72, 0.38);
                    rgb = lerp(hot, cold, saturate(zOut)) * saturate(0.55 + 0.45 * zOut);
                }
                else
                {
                    float t = steps / max(_MaxSteps, 1.0);
                    rgb = float3(1.0, 1.0 - t, 0.25);
                }
                return float4(rgb, 1.0);
            }
            ENDCG
        }
        Pass
        {
            Name "COMPOSITE"
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment fragComp
            #pragma target 3.0
            #include "UnityCG.cginc"

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
            };
            v2f vert(appdata_img v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord;
                return o;
            }
            sampler2D _SRTex;
            sampler2D _GRTex;
            fixed4 fragComp(v2f i) : SV_Target
            {
                fixed4 sr = tex2D(_SRTex, i.uv);
                fixed4 gr = tex2D(_GRTex, i.uv);
                if (gr.a > 0.5)
                    return fixed4(max(sr.rgb, gr.rgb), 1);
                return sr;
            }
            ENDCG
        }
    }
    Fallback Off
}

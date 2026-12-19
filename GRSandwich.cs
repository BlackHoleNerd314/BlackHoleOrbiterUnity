using System;
using System.Collections.Generic;

namespace BlackHoleOrbiter
{
    /// <summary>
    /// CPU copy of the raytracer's Kerr-Schild acceleration sandwich.
    /// Same operations as <see cref="Engine.KerrPair"/>: retarded state, boost
    /// into the source rest frame, spin aligned to +Z, closed-form Christoffels,
    /// contraction with the lowered tangent, un-rotate, un-boost, accumulate.
    /// Does not modify particle caches. The analytic horizon is only the plunge
    /// trigger inside <see cref="FindSurfaceRadius"/>.
    /// </summary>
    public static class GRSandwich
    {
        public static double RPlus(double m, double a)
        {
            double disc = m * m - a * a;
            if (disc <= 0.0)
                return 0.0;
            return m + Math.Sqrt(disc);
        }

        public static double[] Accel(double[] x, double[] k, IList<Particle> sources)
        {
            var acc = new double[4];
            if (sources == null)
                return acc;
            for (int i = 0; i < sources.Count; i++)
            {
                var src = sources[i];
                if (src == null || src.Mass <= 0.0 || src.Cache == null || src.Cache.N <= 0)
                    continue;
                AddSource(x, k, src, acc);
            }
            return acc;
        }

        public static void AddSource(double[] x, double[] k, Particle src, double[] acc)
        {
            double[] xRet, uRet, jRet, dxRot, kRot, q, dkRot, dk;
            double spinA;
            double[,] from, Rfrom;
            if (!TryChart(x, k, src, out xRet, out dxRot, out kRot, out spinA, out from, out Rfrom))
                return;
            q = new double[] { kRot[0], -kRot[1], -kRot[2], -kRot[3] };
            var xRel = new double[] { dxRot[1], dxRot[2], dxRot[3] };
            var gamma = KerrSchild.Christoffel(xRel, src.Mass, spinA);
            dkRot = KerrSchild.GeodesicAcceleration(q, gamma);
            dk = LA.Mul(from, LA.Mul(Rfrom, dkRot));
            acc[0] += dk[0];
            acc[1] += dk[1];
            acc[2] += dk[2];
            acc[3] += dk[3];
        }

        public static double ChartRadius(double[] x, Particle src)
        {
            double[] xRet, dxRot, kRot;
            double spinA;
            double[,] from, Rfrom;
            var dummy = new double[] { -1.0, 0.0, 0.0, 1.0 };
            if (!TryChart(x, dummy, src, out xRet, out dxRot, out kRot, out spinA, out from, out Rfrom))
                return 1e30;
            return KerrSchild.KsR(spinA, dxRot[1], dxRot[2], dxRot[3]);
        }

        /// <summary>
        /// Past-directed null rays. Analytic r+ only starts the plunge, the same
        /// role 2M plays before a merger. The returned radius is where the
        /// summed sandwich stops falling — the surface later rays converge to.
        /// Negative means the bundle did not converge; the shader then falls
        /// back to r+ as a trigger and still requires a converged hit.
        /// </summary>
        public static double FindSurfaceRadius(Particle src, IList<Particle> sources, double[] origin, int rays, int maxSteps)
        {
            if (src == null || src.Mass <= 0.0)
                return -1.0;
            int n = Math.Max(rays, 1);
            int steps = Math.Max(maxSteps, 4);
            var hits = new List<double>(n);
            var aim = new double[] { src.Pos[1] - origin[1], src.Pos[2] - origin[2], src.Pos[3] - origin[3] };
            double aimLen = Math.Sqrt(aim[0] * aim[0] + aim[1] * aim[1] + aim[2] * aim[2]);
            if (aimLen < 1e-8)
                return -1.0;
            aim[0] /= aimLen;
            aim[1] /= aimLen;
            aim[2] /= aimLen;
            double triggerGuess = Math.Max(RPlus(src.Mass, 0.0), 2.0 * src.Mass);
            double cone = Math.Min(0.35, Math.Max(0.02, 4.0 * triggerGuess / aimLen));
            double[] orthoA, orthoB;
            Orthonormal(aim, out orthoA, out orthoB);
            for (int i = 0; i < n; i++)
            {
                double ang = n == 1 ? 0.0 : cone * (i == 0 ? 0.0 : (double)i / (n - 1));
                double az = n <= 1 ? 0.0 : (i * 2.399963229728653);
                double ca = Math.Cos(ang);
                double sa = Math.Sin(ang);
                var dir = new double[]
                {
                    aim[0] * ca + (orthoA[0] * Math.Cos(az) + orthoB[0] * Math.Sin(az)) * sa,
                    aim[1] * ca + (orthoA[1] * Math.Cos(az) + orthoB[1] * Math.Sin(az)) * sa,
                    aim[2] * ca + (orthoA[2] * Math.Cos(az) + orthoB[2] * Math.Sin(az)) * sa
                };
                double len = Math.Sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
                dir[0] /= len;
                dir[1] /= len;
                dir[2] /= len;
                double rHit;
                if (Plunge(src, sources, origin, dir, steps, out rHit))
                    hits.Add(rHit);
            }
            if (hits.Count == 0)
                return -1.0;
            hits.Sort();
            return hits[hits.Count / 2];
        }

        static bool Plunge(Particle src, IList<Particle> sources, double[] origin, double[] dir, int maxSteps, out double rHit)
        {
            rHit = -1.0;
            var x = new double[] { origin[0], origin[1], origin[2], origin[3] };
            var k = new double[] { -1.0, dir[0], dir[1], dir[2] };
            RenormNull(k);
            double rPrev = 1e30;
            bool plunged = false;
            int stable = 0;
            double trigger = Math.Max(2.0 * src.Mass, 1e-3);
            double tFloor = src.CacheTMin;
            for (int step = 0; step < maxSteps; step++)
            {
                double rNow = ChartRadius(x, src);
                if (rNow < 1e20)
                {
                    double aEst = 0.0;
                    trigger = Math.Max(RPlus(src.Mass, aEst), 1e-4);
                    // 2M is the plunge start, matching the merger check. r+ of a
                    // non-spinning hole is 2M, so this is the analytic seed only.
                    if (!plunged && rNow <= (1.0 + 0.02) * Math.Max(2.0 * src.Mass, trigger))
                        plunged = true;
                }
                double h = Math.Max(0.22 * Math.Max(rNow, 1e-3), 1e-4);
                if (h > 1e5)
                    h = 1e5;
                if (plunged)
                    h = Math.Min(h, 0.25 * Math.Max(rNow, 1e-4));
                double remain = (x[0] - tFloor) / Math.Max(-k[0], 1e-6);
                if (remain < h)
                    h = Math.Max(remain, 1e-6);
                var acc = Accel(x, k, sources);
                x[0] += h * k[0];
                x[1] += h * k[1];
                x[2] += h * k[2];
                x[3] += h * k[3];
                k[0] += h * acc[0];
                k[1] += h * acc[1];
                k[2] += h * acc[2];
                k[3] += h * acc[3];
                RenormNull(k);
                double rNext = ChartRadius(x, src);
                if (plunged && rNext < 1e20)
                {
                    double scale = Math.Max(trigger, 1e-3);
                    if (Math.Abs(rNext - rPrev) < 0.02 * scale && rNext <= scale * 1.25)
                        stable++;
                    else
                        stable = 0;
                    if (stable >= 2 || (rNext > rPrev && rPrev <= scale * 1.05))
                    {
                        rHit = Math.Min(rNext, rPrev);
                        return true;
                    }
                }
                rPrev = rNext;
                if (x[0] <= tFloor + 1e-8)
                    break;
            }
            return false;
        }

        public static void RenormNull(double[] k)
        {
            double s = k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
            if (s < 1e-20)
                return;
            double n = Math.Sqrt(s);
            double scale = Math.Abs(k[0]) / n;
            k[1] *= scale;
            k[2] *= scale;
            k[3] *= scale;
            if (k[0] > 0.0)
                k[0] = -k[0];
        }

        static bool TryChart(double[] x, double[] k, Particle src,
            out double[] xRet, out double[] dxRot, out double[] kRot, out double spinA,
            out double[,] from, out double[,] Rfrom)
        {
            xRet = null;
            dxRot = null;
            kRot = null;
            spinA = 0.0;
            from = null;
            Rfrom = null;
            double[] uRet, jRet;
            double lam;
            src.RetardedPosition(x, out xRet, out uRet, out jRet, out lam);
            if (src.DeathTime.HasValue && xRet[0] >= src.DeathTime.Value - 1e-6)
                return false;
            if (src.BirthTime.HasValue && xRet[0] < src.BirthTime.Value - 1e-8)
                return false;
            var v3 = Lorentz.ThreeVelocity(uRet);
            var to = Lorentz.BoostFrom3Vel(new double[] { -v3[0], -v3[1], -v3[2] });
            from = Lorentz.Inverse(to);
            var dx = LA.Mul(to, LA.Sub(x, xRet));
            var jSrc = LA.Mul(to, jRet);
            spinA = Math.Sqrt(Math.Max(Lorentz.Interval(jSrc), 0.0));
            var normJ = Lorentz.Normalize4Spin(jSrc);
            double[] spinUnit = spinA > 1e-8
                ? new double[] { normJ[1], normJ[2], normJ[3] }
                : new double[] { 0.0, 0.0, 1.0 };
            double[,] Rto;
            Lorentz.RotationToAlignSpin(spinUnit, out Rto, out Rfrom);
            dxRot = LA.Mul(Rto, dx);
            kRot = LA.Mul(Rto, LA.Mul(to, k));
            return true;
        }

        static void Orthonormal(double[] aim, out double[] a, out double[] b)
        {
            var tmp = Math.Abs(aim[1]) < 0.9
                ? new double[] { 0.0, 1.0, 0.0 }
                : new double[] { 1.0, 0.0, 0.0 };
            a = Cross(aim, tmp);
            double n = Math.Sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            a[0] /= n;
            a[1] /= n;
            a[2] /= n;
            b = Cross(aim, a);
        }

        static double[] Cross(double[] u, double[] v)
        {
            return new double[]
            {
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0]
            };
        }
    }
}

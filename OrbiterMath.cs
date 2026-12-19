using System;

namespace BlackHoleOrbiter
{
    /// <summary>
    /// Module-level flags and constants from BlackHoleOrbiter.py.
    /// The three domain switches are written every frame from the inspector.
    /// </summary>
    public static class Flags
    {
        public static bool Relativity = true;
        public static bool Gravity = true;
        public static bool Quantum = true;

        public static double AccelStep = 0.05;
        public static double DlambdaFloorFrac = 1e-3;
        public static double DlambdaGrow = 2.0;
        public static double BHResolution = 1.0;
        public static double BHTheta = 0.5;
    }

    /// <summary>
    /// IEEE-754 helpers matching the numpy/math operations used by the engine.
    /// Numpy's global Generator is not reproducible here; Normal() is Box-Muller.
    /// </summary>
    public static class PyRandom
    {
        static Random _rng = new Random();
        static bool _have;
        static double _spare;

        public static void Reseed(int seed)
        {
            _rng = new Random(seed);
            _have = false;
        }

        public static double Normal()
        {
            if (_have)
            {
                _have = false;
                return _spare;
            }
            double u, v, s;
            do
            {
                u = _rng.NextDouble() * 2.0 - 1.0;
                v = _rng.NextDouble() * 2.0 - 1.0;
                s = u * u + v * v;
            } while (s >= 1.0 || s == 0.0);
            double mul = Math.Sqrt(-2.0 * Math.Log(s) / s);
            _spare = v * mul;
            _have = true;
            return u * mul;
        }
    }

    public static class LA
    {
        public static double[] V4()
        {
            return new double[4];
        }

        public static double[] V3()
        {
            return new double[3];
        }

        public static double[] Copy(double[] a)
        {
            var r = new double[a.Length];
            Array.Copy(a, r, a.Length);
            return r;
        }

        public static double[] Vec(double a, double b, double c, double d)
        {
            return new double[] { a, b, c, d };
        }

        public static double[] Vec3(double a, double b, double c)
        {
            return new double[] { a, b, c };
        }

        public static double[,] Eye()
        {
            var m = new double[4, 4];
            m[0, 0] = m[1, 1] = m[2, 2] = m[3, 3] = 1.0;
            return m;
        }

        public static double[,] Eye3()
        {
            var m = new double[3, 3];
            m[0, 0] = m[1, 1] = m[2, 2] = 1.0;
            return m;
        }

        public static double[,] Metric()
        {
            var m = new double[4, 4];
            m[0, 0] = -1.0;
            m[1, 1] = 1.0;
            m[2, 2] = 1.0;
            m[3, 3] = 1.0;
            return m;
        }

        public static double[,] CopyM(double[,] a)
        {
            int n = a.GetLength(0);
            int p = a.GetLength(1);
            var r = new double[n, p];
            Array.Copy(a, r, a.Length);
            return r;
        }

        public static double[,] Transpose(double[,] a)
        {
            int n = a.GetLength(0);
            int p = a.GetLength(1);
            var r = new double[p, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < p; j++)
                    r[j, i] = a[i, j];
            return r;
        }

        public static double[,] Mul(double[,] a, double[,] b)
        {
            var c = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    double s = 0.0;
                    for (int k = 0; k < 4; k++)
                        s += a[i, k] * b[k, j];
                    c[i, j] = s;
                }
            return c;
        }

        public static double[] Mul(double[,] a, double[] v)
        {
            var r = new double[4];
            for (int i = 0; i < 4; i++)
            {
                double s = 0.0;
                for (int k = 0; k < 4; k++)
                    s += a[i, k] * v[k];
                r[i] = s;
            }
            return r;
        }

        public static double[] Mul3(double[,] a, double[] v)
        {
            var r = new double[3];
            for (int i = 0; i < 3; i++)
            {
                double s = 0.0;
                for (int k = 0; k < 3; k++)
                    s += a[i, k] * v[k];
                r[i] = s;
            }
            return r;
        }

        public static double[,] AddM(double[,] a, double[,] b)
        {
            var c = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    c[i, j] = a[i, j] + b[i, j];
            return c;
        }

        public static double[,] ScaleM(double[,] a, double s)
        {
            var c = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    c[i, j] = a[i, j] * s;
            return c;
        }

        public static double[,] Outer(double[] a, double[] b)
        {
            var m = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    m[i, j] = a[i] * b[j];
            return m;
        }

        public static double[] Add(double[] a, double[] b)
        {
            var r = new double[a.Length];
            for (int i = 0; i < a.Length; i++)
                r[i] = a[i] + b[i];
            return r;
        }

        public static double[] Sub(double[] a, double[] b)
        {
            var r = new double[a.Length];
            for (int i = 0; i < a.Length; i++)
                r[i] = a[i] - b[i];
            return r;
        }

        public static double[] Scale(double[] a, double s)
        {
            var r = new double[a.Length];
            for (int i = 0; i < a.Length; i++)
                r[i] = a[i] * s;
            return r;
        }

        public static void AddInPlace(double[] a, double[] b)
        {
            for (int i = 0; i < a.Length; i++)
                a[i] += b[i];
        }

        public static void ScaleInPlace(double[] a, double s)
        {
            for (int i = 0; i < a.Length; i++)
                a[i] *= s;
        }

        public static double Dot(double[] a, double[] b)
        {
            double s = 0.0;
            int n = a.Length < b.Length ? a.Length : b.Length;
            for (int i = 0; i < n; i++)
                s += a[i] * b[i];
            return s;
        }

        public static double Norm(double[] a)
        {
            return Math.Sqrt(Dot(a, a));
        }

        public static double Norm3(double x, double y, double z)
        {
            return Math.Sqrt(x * x + y * y + z * z);
        }

        public static double[] Spatial(double[] a)
        {
            return new double[] { a[1], a[2], a[3] };
        }

        public static bool AllFinite(double[] a)
        {
            for (int i = 0; i < a.Length; i++)
                if (double.IsNaN(a[i]) || double.IsInfinity(a[i]))
                    return false;
            return true;
        }

        public static double[,] Inv3(double[,] m)
        {
            double a = m[0, 0], b = m[0, 1], c = m[0, 2];
            double d = m[1, 0], e = m[1, 1], f = m[1, 2];
            double g = m[2, 0], h = m[2, 1], i = m[2, 2];
            double A = e * i - f * h;
            double B = f * g - d * i;
            double C = d * h - e * g;
            double det = a * A + b * B + c * C;
            double inv = 1.0 / det;
            var r = new double[3, 3];
            r[0, 0] = A * inv;
            r[0, 1] = (c * h - b * i) * inv;
            r[0, 2] = (b * f - c * e) * inv;
            r[1, 0] = B * inv;
            r[1, 1] = (a * i - c * g) * inv;
            r[1, 2] = (c * d - a * f) * inv;
            r[2, 0] = C * inv;
            r[2, 1] = (b * g - a * h) * inv;
            r[2, 2] = (a * e - b * d) * inv;
            return r;
        }

        public static double[,] SpatialBlock(double[,] m)
        {
            var r = new double[3, 3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    r[i, j] = m[i + 1, j + 1];
            return r;
        }
    }

    public static class Lorentz
    {
        static double[,] BoostRapidity(double Kx, double Ky, double Kz)
        {
            double K2 = Kx * Kx + Ky * Ky + Kz * Kz;
            var L = LA.Eye();
            if (K2 == 0.0)
                return L;
            double phi = Math.Sqrt(K2);
            double ch = Math.Cosh(phi);
            double sh = Math.Sinh(phi);
            double nx = Kx / phi;
            double ny = Ky / phi;
            double nz = Kz / phi;
            L[0, 0] = ch;
            L[0, 1] = nx * sh;
            L[0, 2] = ny * sh;
            L[0, 3] = nz * sh;
            L[1, 0] = nx * sh;
            L[2, 0] = ny * sh;
            L[3, 0] = nz * sh;
            double f = ch - 1.0;
            L[1, 1] = 1.0 + f * nx * nx;
            L[1, 2] = f * nx * ny;
            L[1, 3] = f * nx * nz;
            L[2, 1] = f * ny * nx;
            L[2, 2] = 1.0 + f * ny * ny;
            L[2, 3] = f * ny * nz;
            L[3, 1] = f * nz * nx;
            L[3, 2] = f * nz * ny;
            L[3, 3] = 1.0 + f * nz * nz;
            return L;
        }

        static double[,] Rodrigues(double Jx, double Jy, double Jz)
        {
            double J2 = Jx * Jx + Jy * Jy + Jz * Jz;
            var R4 = LA.Eye();
            if (J2 == 0.0)
                return R4;
            var K = new double[3, 3];
            K[0, 1] = -Jz;
            K[0, 2] = Jy;
            K[1, 0] = Jz;
            K[1, 2] = -Jx;
            K[2, 0] = -Jy;
            K[2, 1] = Jx;
            double phi = Math.Sqrt(J2);
            double[,] Rs;
            if (phi < 1e-6)
            {
                var K2 = Mul3(K, K);
                var K3 = Mul3(K2, K);
                var K4 = Mul3(K2, K2);
                Rs = LA.Eye3();
                Add3InPlace(Rs, K);
                Add3InPlace(Rs, Scale3(K2, 0.5));
                Add3InPlace(Rs, Scale3(K3, 1.0 / 6.0));
                Add3InPlace(Rs, Scale3(K4, 1.0 / 24.0));
            }
            else
            {
                double s = Math.Sin(phi) / phi;
                double c = (1.0 - Math.Cos(phi)) / J2;
                var KK = Mul3(K, K);
                Rs = LA.Eye3();
                Add3InPlace(Rs, Scale3(K, s));
                Add3InPlace(Rs, Scale3(KK, c));
            }
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    R4[i + 1, j + 1] = Rs[i, j];
            return R4;
        }

        static double[,] Mul3(double[,] a, double[,] b)
        {
            var c = new double[3, 3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                {
                    double s = 0.0;
                    for (int k = 0; k < 3; k++)
                        s += a[i, k] * b[k, j];
                    c[i, j] = s;
                }
            return c;
        }

        static double[,] Scale3(double[,] a, double s)
        {
            var c = new double[3, 3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    c[i, j] = a[i, j] * s;
            return c;
        }

        static void Add3InPlace(double[,] a, double[,] b)
        {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    a[i, j] += b[i, j];
        }

        static double[,] Expm4(double[,] M)
        {
            double n1 = 0.0;
            for (int j = 0; j < 4; j++)
            {
                double col = 0.0;
                for (int i = 0; i < 4; i++)
                    col += Math.Abs(M[i, j]);
                if (col > n1)
                    n1 = col;
            }
            int s = 0;
            if (n1 > 0.5)
                s = (int)Math.Ceiling(Math.Log(n1 / 0.5) / Math.Log(2.0));
            double scale = Math.Pow(2.0, s);
            var A = LA.ScaleM(M, 1.0 / scale);
            var term = LA.Eye();
            var output = LA.Eye();
            for (int k = 1; k < 16; k++)
            {
                term = LA.ScaleM(LA.Mul(term, A), 1.0 / k);
                output = LA.AddM(output, term);
            }
            for (int i = 0; i < s; i++)
                output = LA.Mul(output, output);
            return output;
        }

        public static double[,] TransformMatrix(double Kx, double Ky, double Kz,
                                                 double Jx, double Jy, double Jz)
        {
            bool pureK = Jx == 0.0 && Jy == 0.0 && Jz == 0.0;
            bool pureJ = Kx == 0.0 && Ky == 0.0 && Kz == 0.0;
            if (pureK && pureJ)
                return LA.Eye();
            if (pureK)
                return BoostRapidity(Kx, Ky, Kz);
            if (pureJ)
                return Rodrigues(Jx, Jy, Jz);
            var M = new double[4, 4];
            M[0, 1] = Kx;
            M[0, 2] = Ky;
            M[0, 3] = Kz;
            M[1, 0] = Kx;
            M[1, 2] = -Jz;
            M[1, 3] = Jy;
            M[2, 0] = Ky;
            M[2, 1] = Jz;
            M[2, 3] = -Jx;
            M[3, 0] = Kz;
            M[3, 1] = -Jy;
            M[3, 2] = Jx;
            return Expm4(M);
        }

        public static double[,] BoostFrom3Vel(double[] v3)
        {
            double vx = v3[0], vy = v3[1], vz = v3[2];
            double vmag = Math.Sqrt(vx * vx + vy * vy + vz * vz);
            if (vmag < 1e-14)
                return LA.Eye();
            double vmagC = Math.Min(vmag, 1.0 - 1e-10);
            double rapidity = Atanh(vmagC);
            double nx = vx / vmag, ny = vy / vmag, nz = vz / vmag;
            return TransformMatrix(nx * rapidity, ny * rapidity, nz * rapidity, 0.0, 0.0, 0.0);
        }

        public static double Atanh(double x)
        {
            return 0.5 * Math.Log((1.0 + x) / (1.0 - x));
        }

        public static double[,] Inverse(double[,] lambda)
        {
            var eta = LA.Metric();
            return LA.Mul(LA.Mul(eta, LA.Transpose(lambda)), eta);
        }

        public static void RotationToAlignSpin(double[] spinUnit, out double[,] R, out double[,] Rinv)
        {
            double nx = spinUnit[0], ny = spinUnit[1], nz = spinUnit[2];
            double cosTheta = Math.Max(-1.0, Math.Min(1.0, nz));
            if (cosTheta > 1.0 - 1e-12)
            {
                R = LA.Eye();
                Rinv = LA.Eye();
                return;
            }
            if (cosTheta < -1.0 + 1e-12)
            {
                R = TransformMatrix(0, 0, 0, Math.PI, 0, 0);
                Rinv = TransformMatrix(0, 0, 0, -Math.PI, 0, 0);
                return;
            }
            double theta = Math.Acos(cosTheta);
            double sinTheta = Math.Sqrt(Math.Max(1.0 - cosTheta * cosTheta, 0.0));
            double omx = theta * ny / sinTheta;
            double omy = -theta * nx / sinTheta;
            R = TransformMatrix(0, 0, 0, omx, omy, 0.0);
            Rinv = TransformMatrix(0, 0, 0, -omx, -omy, 0.0);
        }

        public static double Interval(double[] v)
        {
            return -v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        }

        public static double[] Normalize4Velocity(double[] u)
        {
            double n2 = Interval(u);
            if (Math.Abs(n2) < 1e-14)
                return LA.Copy(u);
            return LA.Scale(u, 1.0 / Math.Sqrt(Math.Max(-n2, 1e-14)));
        }

        public static double[] Normalize4Spin(double[] j)
        {
            double n2 = Interval(j);
            if (Math.Abs(n2) < 1e-14)
                return LA.Copy(j);
            return LA.Scale(j, 1.0 / Math.Sqrt(Math.Max(n2, 1e-14)));
        }

        public static double[] FourVelocityFrom3(double vx, double vy, double vz)
        {
            double vmag = Math.Sqrt(vx * vx + vy * vy + vz * vz);
            vmag = Math.Min(vmag, 1.0 - 1e-10);
            double gamma = 1.0 / Math.Sqrt(1.0 - vmag * vmag);
            return LA.Vec(gamma, gamma * vx, gamma * vy, gamma * vz);
        }

        public static double[] ThreeVelocity(double[] u)
        {
            if (Math.Abs(u[0]) < 1e-14)
                return LA.V3();
            return new double[] { u[1] / u[0], u[2] / u[0], u[3] / u[0] };
        }

        public static double[] InitializeSpinVector(double[] j, double[] u)
        {
            j[0] = (j[1] * u[1] + j[2] * u[2] + j[3] * u[3]) / u[0];
            return j;
        }
    }

    public static class KerrSchild
    {
        public static double KsR(double a, double x, double y, double z)
        {
            double R2 = x * x + y * y + z * z;
            double Ra = R2 - a * a;
            double b3 = Math.Sqrt(Ra * Ra + 4.0 * a * a * z * z);
            double r2 = (Ra + b3) * 0.5;
            return Math.Sqrt(Math.Max(r2, 0.0));
        }

        public static double KsH(double m, double a, double r, double z)
        {
            double denom = r * r * r * r + a * a * z * z;
            if (denom < 1e-30)
                return 0.0;
            return 2.0 * m * r * r * r / denom;
        }

        public static double[] KsL(double a, double r, double x, double y, double z)
        {
            var L = LA.V4();
            double denom = r * r + a * a;
            L[0] = 1.0;
            if (denom > 1e-30)
            {
                L[1] = (r * x + a * y) / denom;
                L[2] = (r * y - a * x) / denom;
            }
            if (r > 1e-30)
                L[3] = z / r;
            return L;
        }

        public static void KsDerivatives(double m, double a, double x, double y, double z,
            out double H, out double[] L, out double[] dH, out double[,] dL)
        {
            double R2 = x * x + y * y + z * z;
            double Ra = R2 - a * a;
            double b3 = Math.Sqrt(Ra * Ra + 4.0 * a * a * z * z);
            double r2 = (Ra + b3) * 0.5;
            double r = Math.Sqrt(Math.Max(r2, 0.0));
            H = KsH(m, a, r, z);
            L = KsL(a, r, x, y, z);
            dH = LA.V3();
            dL = new double[3, 4];
            if (r < 1e-30 || b3 < 1e-30)
                return;
            double cxy = 1.0 + Ra / b3;
            double cz = 1.0 + (Ra + 2.0 * a * a) / b3;
            double s = 0.5 / r;
            double drx = x * cxy * s;
            double dry = y * cxy * s;
            double drz = z * cz * s;
            double D = r * r * r * r + a * a * z * z;
            double[] dr = new double[] { drx, dry, drz };
            if (D >= 1e-30)
            {
                double r3 = r * r * r;
                double N = 2.0 * m * r3;
                for (int k = 0; k < 3; k++)
                {
                    double dN = 6.0 * m * r * r * dr[k];
                    double dD = 4.0 * r3 * dr[k];
                    if (k == 2)
                        dD += 2.0 * a * a * z;
                    dH[k] = (dN * D - N * dD) / (D * D);
                }
            }
            double Q = r * r + a * a;
            if (Q > 1e-30)
            {
                double num1 = r * x + a * y;
                double num2 = r * y - a * x;
                double[] dnum1 = new double[] { drx * x + r, dry * x + a, drz * x };
                double[] dnum2 = new double[] { drx * y - a, dry * y + r, drz * y };
                double QQ = Q * Q;
                for (int k = 0; k < 3; k++)
                {
                    double dQ = 2.0 * r * dr[k];
                    dL[k, 1] = (dnum1[k] * Q - num1 * dQ) / QQ;
                    dL[k, 2] = (dnum2[k] * Q - num2 * dQ) / QQ;
                }
            }
            if (r > 1e-30)
            {
                double r2i = 1.0 / (r * r);
                dL[0, 3] = -z * drx * r2i;
                dL[1, 3] = -z * dry * r2i;
                dL[2, 3] = (r - z * drz) * r2i;
            }
        }

        public static double[,] TetradRestframe(double m, double a, double[] x3)
        {
            double x = x3[0], y = x3[1], z = x3[2];
            var eta = LA.Metric();
            double r = KsR(a, x, y, z);
            double H = KsH(m, a, r, z);
            var L = KsL(a, r, x, y, z);
            var l = LA.Mul(eta, L);
            return LA.AddM(LA.Eye(), LA.ScaleM(LA.Outer(L, l), 0.5 * H));
        }

        public static double[,] MetricRestframe(double m, double a0, double[] x3)
        {
            double x = x3[0], y = x3[1], z = x3[2];
            double r = KsR(a0, x, y, z);
            double H = KsH(m, a0, r, z);
            var L = KsL(a0, r, x, y, z);
            return LA.AddM(LA.Metric(), LA.ScaleM(LA.Outer(L, L), H));
        }

        public static double[,] InverseRestframe(double m, double a0, double[] x3)
        {
            double x = x3[0], y = x3[1], z = x3[2];
            double r = KsR(a0, x, y, z);
            double H = KsH(m, a0, r, z);
            var L = KsL(a0, r, x, y, z);
            var eta = LA.Metric();
            var l = LA.Mul(eta, L);
            return LA.AddM(eta, LA.ScaleM(LA.Outer(l, l), -H));
        }

        public static double[,,] Christoffel(double[] x3, double m, double a)
        {
            double x = x3[0], y = x3[1], z = x3[2];
            double H;
            double[] L;
            double[] dH;
            double[,] dL;
            KsDerivatives(m, a, x, y, z, out H, out L, out dH, out dL);
            var dg = new double[4, 4, 4];
            var LL = LA.Outer(L, L);
            for (int k = 0; k < 3; k++)
            {
                var dLk = new double[4];
                for (int mu = 0; mu < 4; mu++)
                    dLk[mu] = dL[k, mu];
                var term = LA.ScaleM(LL, dH[k]);
                var cross = LA.AddM(LA.Outer(dLk, L), LA.Outer(L, dLk));
                term = LA.AddM(term, LA.ScaleM(cross, H));
                for (int mu = 0; mu < 4; mu++)
                    for (int nu = 0; nu < 4; nu++)
                        dg[k + 1, mu, nu] = term[mu, nu];
            }
            var ginv = InverseRestframe(m, a, x3);
            var G = new double[4, 4, 4];
            for (int mm = 0; mm < 4; mm++)
                for (int aa = 0; aa < 4; aa++)
                    for (int bb = 0; bb < 4; bb++)
                    {
                        double ssum = 0.0;
                        for (int n = 0; n < 4; n++)
                            ssum += ginv[mm, n] * (dg[aa, n, bb] + dg[bb, n, aa] - dg[n, aa, bb]);
                        G[mm, aa, bb] = 0.5 * ssum;
                    }
            return G;
        }

        public static double[] GeodesicAcceleration(double[] u, double[,,] gamma)
        {
            var acc = LA.V4();
            for (int m = 0; m < 4; m++)
            {
                double s = 0.0;
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        s += gamma[m, a, b] * u[a] * u[b];
                acc[m] = -s;
            }
            return acc;
        }

        public static double[] GeodesicSpinTransport(double[] j, double[] u, double[,,] gamma)
        {
            var dj = LA.V4();
            for (int m = 0; m < 4; m++)
            {
                double s = 0.0;
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        s += gamma[m, a, b] * j[a] * u[b];
                dj[m] = -s;
            }
            return dj;
        }
    }
}

using System;

namespace BlackHoleOrbiter
{
    /// <summary>
    /// Columnar worldline cache. Port of TrajectoryCache.
    /// </summary>
    public class TrajectoryCache
    {
        double[] _t;
        double[,] _pos;
        double[,] _vel;
        double[,] _spin;
        double[] _lam;
        public int N;

        public TrajectoryCache(int capacity = 64)
        {
            int cap = Math.Max(capacity, 1);
            _t = new double[cap];
            _pos = new double[cap, 4];
            _vel = new double[cap, 4];
            _spin = new double[cap, 4];
            _lam = new double[cap];
            N = 0;
        }

        public int Count { get { return N; } }
        public bool HasRows { get { return N > 0; } }

        public double TAt(int i) { return _t[Index(i)]; }

        void Grow(int need)
        {
            int cap = _t.Length;
            if (need <= cap)
                return;
            int newCap = cap;
            while (newCap < need)
                newCap *= 2;
            int n = N;
            var t = new double[newCap];
            var pos = new double[newCap, 4];
            var vel = new double[newCap, 4];
            var spin = new double[newCap, 4];
            var lam = new double[newCap];
            Array.Copy(_t, t, n);
            CopyRows(_pos, pos, n);
            CopyRows(_vel, vel, n);
            CopyRows(_spin, spin, n);
            Array.Copy(_lam, lam, n);
            _t = t;
            _pos = pos;
            _vel = vel;
            _spin = spin;
            _lam = lam;
        }

        static void CopyRows(double[,] src, double[,] dst, int n)
        {
            for (int i = 0; i < n; i++)
                for (int k = 0; k < 4; k++)
                    dst[i, k] = src[i, k];
        }

        static double[] Row(double[,] m, int i)
        {
            return new double[] { m[i, 0], m[i, 1], m[i, 2], m[i, 3] };
        }

        public int Append(double[] pos, double[] vel, double[] spin, double lam, double? t = null)
        {
            pos = As4(pos);
            vel = As4(vel);
            spin = As4(spin);
            double tt = t.HasValue ? t.Value : pos[0];
            int i = N;
            Grow(i + 1);
            _t[i] = tt;
            for (int k = 0; k < 4; k++)
            {
                _pos[i, k] = pos[k];
                _vel[i, k] = vel[k];
                _spin[i, k] = spin[k];
            }
            _lam[i] = lam;
            N = i + 1;
            return i;
        }

        static double[] As4(double[] a)
        {
            if (a.Length == 4)
                return a;
            var r = new double[4];
            for (int i = 0; i < 4 && i < a.Length; i++)
                r[i] = a[i];
            return r;
        }

        public void CopyState(int index, out double[] pos, out double[] vel, out double[] spin, out double lam)
        {
            int i = Index(index);
            pos = Row(_pos, i);
            vel = Row(_vel, i);
            spin = Row(_spin, i);
            lam = _lam[i];
        }

        public void Write(int index, double[] pos, double[] vel, double[] spin, double lam, double? t = null)
        {
            int i = Index(index);
            pos = As4(pos);
            vel = As4(vel);
            spin = As4(spin);
            double tt = t.HasValue ? t.Value : pos[0];
            _t[i] = tt;
            for (int k = 0; k < 4; k++)
            {
                _pos[i, k] = pos[k];
                _vel[i, k] = vel[k];
                _spin[i, k] = spin[k];
            }
            _lam[i] = lam;
        }

        public void Truncate(int n)
        {
            if (n < 0)
                n = 0;
            if (n > N)
                n = N;
            N = n;
        }

        public void Clear()
        {
            N = 0;
        }

        int Index(int index)
        {
            int i = index;
            if (i < 0)
                i += N;
            if (i < 0 || i >= N)
                throw new IndexOutOfRangeException("trajectory cache index out of range");
            return i;
        }

        void Bracket(double tQuery, out int lo, out int hi, out double frac)
        {
            int n = N;
            if (n <= 0)
                throw new IndexOutOfRangeException("interpolate on an empty trajectory cache");
            if (n == 1 || tQuery <= _t[0])
            {
                lo = 0;
                hi = 0;
                frac = 0.0;
                return;
            }
            int last = n - 1;
            if (tQuery >= _t[last])
            {
                lo = last;
                hi = last;
                frac = 0.0;
                return;
            }
            int loB = 0;
            int hiB = n;
            while (loB < hiB)
            {
                int mid = (loB + hiB) >> 1;
                if (_t[mid] <= tQuery)
                    loB = mid + 1;
                else
                    hiB = mid;
            }
            hi = loB;
            if (hi >= n)
                hi = last;
            lo = hi - 1;
            if (lo < 0)
            {
                lo = 0;
                hi = 0;
                frac = 0.0;
                return;
            }
            double dt = _t[hi] - _t[lo];
            if (dt < 1e-15)
            {
                hi = lo;
                frac = 0.0;
                return;
            }
            frac = (tQuery - _t[lo]) / dt;
        }

        public void InterpolateAt(double tQuery, out double[] pos, out double[] vel, out double[] spin, out double lam)
        {
            int lo, hi;
            double frac;
            Bracket(tQuery, out lo, out hi, out frac);
            if (frac == 0.0)
            {
                pos = Row(_pos, lo);
                vel = Row(_vel, lo);
                spin = Row(_spin, lo);
                lam = _lam[lo];
                return;
            }
            pos = new double[4];
            vel = new double[4];
            spin = new double[4];
            for (int k = 0; k < 4; k++)
            {
                pos[k] = _pos[lo, k] + frac * (_pos[hi, k] - _pos[lo, k]);
                vel[k] = _vel[lo, k] + frac * (_vel[hi, k] - _vel[lo, k]);
                spin[k] = _spin[lo, k] + frac * (_spin[hi, k] - _spin[lo, k]);
            }
            lam = _lam[lo] + frac * (_lam[hi] - _lam[lo]);
        }

        public double[] PositionAt(double tQuery)
        {
            int lo, hi;
            double frac;
            Bracket(tQuery, out lo, out hi, out frac);
            if (frac == 0.0)
                return Row(_pos, lo);
            var pos = new double[4];
            for (int k = 0; k < 4; k++)
                pos[k] = _pos[lo, k] + frac * (_pos[hi, k] - _pos[lo, k]);
            return pos;
        }

        public void TransformInPlace(double[,] L, double[] xObs)
        {
            int n = N;
            if (n == 0)
                return;
            for (int i = 0; i < n; i++)
            {
                var p = new double[4];
                var v = new double[4];
                var s = new double[4];
                for (int k = 0; k < 4; k++)
                {
                    p[k] = _pos[i, k] - xObs[k];
                    v[k] = _vel[i, k];
                    s[k] = _spin[i, k];
                }
                // row @ L.T  ==  (L @ column)
                var p2 = LA.Mul(L, p);
                var v2 = LA.Mul(L, v);
                var s2 = LA.Mul(L, s);
                for (int k = 0; k < 4; k++)
                {
                    _pos[i, k] = p2[k];
                    _vel[i, k] = v2[k];
                    _spin[i, k] = s2[k];
                }
                _t[i] = _pos[i, 0];
            }
            if (n <= 1)
                return;
            var order = new int[n];
            for (int i = 0; i < n; i++)
                order[i] = i;
            Array.Sort(order, delegate (int a, int b)
            {
                int c = _t[a].CompareTo(_t[b]);
                if (c != 0)
                    return c;
                return a.CompareTo(b);
            });
            bool sorted = true;
            for (int i = 0; i < n; i++)
                if (order[i] != i)
                {
                    sorted = false;
                    break;
                }
            if (sorted)
                return;
            var t = new double[n];
            var pos = new double[n, 4];
            var vel = new double[n, 4];
            var spin = new double[n, 4];
            var lam = new double[n];
            for (int i = 0; i < n; i++)
            {
                int src = order[i];
                t[i] = _t[src];
                lam[i] = _lam[src];
                for (int k = 0; k < 4; k++)
                {
                    pos[i, k] = _pos[src, k];
                    vel[i, k] = _vel[src, k];
                    spin[i, k] = _spin[src, k];
                }
            }
            for (int i = 0; i < n; i++)
            {
                _t[i] = t[i];
                _lam[i] = lam[i];
                for (int k = 0; k < 4; k++)
                {
                    _pos[i, k] = pos[i, k];
                    _vel[i, k] = vel[i, k];
                    _spin[i, k] = spin[i, k];
                }
            }
        }
    }
}

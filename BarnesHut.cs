using System;
using System.Collections.Generic;

namespace BlackHoleOrbiter
{
    /// <summary>
    /// Instantaneous monopole. Distant cells have no worldline of their own.
    /// </summary>
    public class CellSource : ISource
    {
        public double[] Pos;
        public double[] Vel;
        public double[] Spin;
        public double Mass;
        public string Name = "";

        public CellSource(double[] pos, double[] vel, double[] spin, double mass)
        {
            Pos = pos;
            Vel = vel;
            Spin = spin;
            Mass = mass;
        }

        double[] ISource.Pos { get { return Pos; } }
        double[] ISource.Vel { get { return Vel; } }
        double[] ISource.Spin { get { return Spin; } }
        double ISource.Mass { get { return Mass; } }
        string ISource.Name { get { return Name; } }

        public void RetardedPosition(double[] observerPos4, out double[] pos, out double[] vel, out double[] spin, out double lam)
        {
            pos = LA.Copy(Pos);
            vel = LA.Copy(Vel);
            spin = LA.Copy(Spin);
            lam = 0.0;
        }
    }

    public class BHNode
    {
        static readonly double[,] OctOff = new double[,]
        {
            { -1, -1, -1 },
            { 1, -1, -1 },
            { -1, 1, -1 },
            { 1, 1, -1 },
            { -1, -1, 1 },
            { 1, -1, 1 },
            { -1, 1, 1 },
            { 1, 1, 1 },
        };

        public double[] Center;
        public double Size;
        public List<Particle> Particles = new List<Particle>();
        public BHNode[] Children;
        public int Count;
        double _mass;
        double[] _com = new double[3];
        double[] _mom = new double[4];
        double[] _spinM = new double[4];
        double _tM;
        public CellSource Source;

        public BHNode(double[] center, double size)
        {
            Center = center;
            Size = size;
        }

        static int Octant(double[] pos, double[] center)
        {
            int i = 0;
            if (pos[0] >= center[0]) i |= 1;
            if (pos[1] >= center[1]) i |= 2;
            if (pos[2] >= center[2]) i |= 4;
            return i;
        }

        public void Insert(Particle p)
        {
            double m = p.Mass;
            Count += 1;
            _mass += m;
            _com[0] += m * p.Pos[1];
            _com[1] += m * p.Pos[2];
            _com[2] += m * p.Pos[3];
            for (int k = 0; k < 4; k++)
            {
                _mom[k] += m * p.Vel[k];
                _spinM[k] += m * p.Spin[k];
            }
            _tM += m * p.Pos[0];
            if (Children != null)
            {
                Place(p);
                return;
            }
            Particles.Add(p);
            if (Particles.Count > 1 && Size > Flags.BHResolution)
                Split();
        }

        void Split()
        {
            var pts = Particles;
            Particles = new List<Particle>();
            Children = new BHNode[8];
            for (int i = 0; i < pts.Count; i++)
                Place(pts[i]);
        }

        void Place(Particle p)
        {
            var x = new double[] { p.Pos[1], p.Pos[2], p.Pos[3] };
            int i = Octant(x, Center);
            var child = Children[i];
            if (child == null)
            {
                var c = new double[3];
                for (int k = 0; k < 3; k++)
                    c[k] = Center[k] + OctOff[i, k] * (Size * 0.25);
                child = new BHNode(c, Size * 0.5);
                Children[i] = child;
            }
            child.Insert(p);
        }

        public void FinalizeNode()
        {
            if (Count > 1 && _mass > 0.0)
            {
                double inv = 1.0 / _mass;
                var com = new double[] { _com[0] * inv, _com[1] * inv, _com[2] * inv };
                var vel = LA.Scale(_mom, inv);
                var spin = LA.Scale(_spinM, inv);
                if (Flags.Relativity)
                    vel = Lorentz.Normalize4Velocity(vel);
                else
                {
                    vel = LA.Copy(vel);
                    vel[0] = 1.0;
                }
                Source = new CellSource(
                    new double[] { _tM * inv, com[0], com[1], com[2] },
                    vel, spin, _mass);
            }
            if (Children != null)
            {
                for (int i = 0; i < 8; i++)
                    if (Children[i] != null)
                        Children[i].FinalizeNode();
            }
        }

        bool AcceptMonopole(double[] x3)
        {
            if (Source == null)
                return false;
            double dx = x3[0] - Source.Pos[1];
            double dy = x3[1] - Source.Pos[2];
            double dz = x3[2] - Source.Pos[3];
            double dist = Math.Sqrt(dx * dx + dy * dy + dz * dz);
            return Size / Math.Max(dist, 1e-30) < Flags.BHTheta;
        }

        public void Kerr(Particle particle, double[] pos4Eps, double[] duTotal, double[] djTotal, ref System.Numerics.Complex psi)
        {
            var x3 = new double[] { particle.Pos[1], particle.Pos[2], particle.Pos[3] };
            WalkKerr(this, particle, pos4Eps, x3, duTotal, djTotal, ref psi);
        }

        static void WalkKerr(BHNode node, Particle particle, double[] pos4Eps, double[] x3,
            double[] duTotal, double[] djTotal, ref System.Numerics.Complex psi)
        {
            if (node == null || node.Count == 0)
                return;
            if (node.Children == null || node.Size <= Flags.BHResolution || node.Count == 1)
            {
                for (int i = 0; i < node.Particles.Count; i++)
                {
                    double[] du, dj;
                    System.Numerics.Complex ppsi;
                    Engine.KerrPair(particle, node.Particles[i], pos4Eps, out du, out dj, out ppsi);
                    for (int k = 0; k < 4; k++)
                    {
                        duTotal[k] += du[k];
                        djTotal[k] += dj[k];
                    }
                    psi += ppsi;
                }
                return;
            }
            if (node.AcceptMonopole(x3))
            {
                double[] du, dj;
                System.Numerics.Complex ppsi;
                Engine.KerrPair(particle, node.Source, pos4Eps, out du, out dj, out ppsi);
                for (int k = 0; k < 4; k++)
                {
                    duTotal[k] += du[k];
                    djTotal[k] += dj[k];
                }
                psi += ppsi;
                return;
            }
            for (int i = 0; i < 8; i++)
                WalkKerr(node.Children[i], particle, pos4Eps, x3, duTotal, djTotal, ref psi);
        }

        public double[] Newton(Particle particle)
        {
            var duTotal = LA.V4();
            var x3 = new double[] { particle.Pos[1], particle.Pos[2], particle.Pos[3] };
            WalkNewton(this, particle, x3, duTotal);
            return duTotal;
        }

        static void WalkNewton(BHNode node, Particle particle, double[] x3, double[] duTotal)
        {
            if (node == null || node.Count == 0)
                return;
            if (node.Children == null || node.Size <= Flags.BHResolution || node.Count == 1)
            {
                for (int i = 0; i < node.Particles.Count; i++)
                {
                    var src = node.Particles[i];
                    double dx = particle.Pos[1] - src.Pos[1];
                    double dy = particle.Pos[2] - src.Pos[2];
                    double dz = particle.Pos[3] - src.Pos[3];
                    double r = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                    double inv = src.Mass / (r * r * r);
                    duTotal[1] += -inv * dx;
                    duTotal[2] += -inv * dy;
                    duTotal[3] += -inv * dz;
                }
                return;
            }
            if (node.AcceptMonopole(x3))
            {
                double dx = particle.Pos[1] - node.Source.Pos[1];
                double dy = particle.Pos[2] - node.Source.Pos[2];
                double dz = particle.Pos[3] - node.Source.Pos[3];
                double r = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                double inv = node.Source.Mass / (r * r * r);
                duTotal[1] += -inv * dx;
                duTotal[2] += -inv * dy;
                duTotal[3] += -inv * dz;
                return;
            }
            for (int i = 0; i < 8; i++)
                WalkNewton(node.Children[i], particle, x3, duTotal);
        }

        public static BHNode Build(IList<Particle> sources)
        {
            if (sources == null || sources.Count == 0)
                return new BHNode(new double[3], Flags.BHResolution);
            double lo0 = sources[0].Pos[1], lo1 = sources[0].Pos[2], lo2 = sources[0].Pos[3];
            double hi0 = lo0, hi1 = lo1, hi2 = lo2;
            for (int i = 1; i < sources.Count; i++)
            {
                var p = sources[i].Pos;
                if (p[1] < lo0) lo0 = p[1];
                if (p[2] < lo1) lo1 = p[2];
                if (p[3] < lo2) lo2 = p[3];
                if (p[1] > hi0) hi0 = p[1];
                if (p[2] > hi1) hi1 = p[2];
                if (p[3] > hi2) hi2 = p[3];
            }
            var center = new double[] { 0.5 * (lo0 + hi0), 0.5 * (lo1 + hi1), 0.5 * (lo2 + hi2) };
            double size = Math.Max(hi0 - lo0, Math.Max(hi1 - lo1, hi2 - lo2));
            if (size < Flags.BHResolution)
                size = Flags.BHResolution;
            else
                size *= 1.0 + 1e-9;
            var root = new BHNode(center, size);
            for (int i = 0; i < sources.Count; i++)
                root.Insert(sources[i]);
            root.FinalizeNode();
            return root;
        }
    }
}

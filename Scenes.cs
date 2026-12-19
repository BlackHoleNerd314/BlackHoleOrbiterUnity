using System;
using System.Collections.Generic;

namespace BlackHoleOrbiter
{
    public static class Scenes
    {
        public static List<Particle> SpawnGrid(int n, double spacing, double M)
        {
            var pts = new List<Particle>();
            for (int i = 0; i < n; i++)
            {
                double x = PyRandom.Normal() * spacing;
                double y = PyRandom.Normal() * spacing;
                double z = PyRandom.Normal() * spacing;
                var spin = new double[] { 0.0, PyRandom.Normal(), PyRandom.Normal(), PyRandom.Normal() };
                pts.Add(new Particle(
                    new double[] { 0.0, x, y, z },
                    Lorentz.FourVelocityFrom3(0, 0, 0),
                    spin,
                    M,
                    "p" + i));
            }
            return pts;
        }

        public static void RunExampleDebug(int n, double t, double r, double m,
            out List<Particle> particles, out string observerName, out double dlambda)
        {
            particles = SpawnGrid(n, r, m);
            observerName = particles[0].Name;
            dlambda = t;
        }

        public static void RunExample(out List<Particle> particles, out string observerName, out double dlambda)
        {
            double M = 10.0;
            double r0 = 100.0;
            double vc = Math.Sqrt(M / r0);
            double tRet0 = Math.Sqrt(r0 * r0 + (r0 * 15.0) * (r0 * 15.0));
            var p1 = new Particle(
                new double[] { -tRet0, 0.0, -r0, r0 * 15.0 },
                Lorentz.FourVelocityFrom3(vc / 2.0, 0.0, 0.0),
                new double[] { 0.0, 0.4, 0.3, 1.2 },
                M, "p1");
            p1.BirthTime = p1.Pos[0];
            var p2 = new Particle(
                new double[] { -tRet0, 0.0, r0, r0 * 15.0 },
                Lorentz.FourVelocityFrom3(-vc / 2.0, 0.0, 0.0),
                new double[] { 0.0, 0.0, 0.0, 0.0 },
                M, "p2");
            p2.BirthTime = p2.Pos[0];
            var p3 = new Particle(
                new double[] { 0.0, 0, 0, 0 },
                Lorentz.FourVelocityFrom3(0, 0, 0),
                new double[] { 0, 0, 0, 0 },
                M, "p3");
            p3.BirthTime = p3.Pos[0];
            particles = new List<Particle> { p1, p2, p3 };
            observerName = "p3";
            dlambda = 10.0;
        }

        static Particle Corner(double x, double y, double z, double M, double[] vel, double[] spin, string name)
        {
            var p = new Particle(new double[] { 0, x, y, z }, vel, spin, M, name);
            p.BirthTime = p.Pos[0];
            return p;
        }

        public static void RunCubeDemo(out List<Particle> particles, out string observerName, out double dlambda)
        {
            double M = 1.0;
            double r = 1000.0;
            var vel = Lorentz.FourVelocityFrom3(0, 0, 0);
            var spin = new double[] { 0, 0, 0, 0 };
            double h = r / 2.0;
            particles = new List<Particle>
            {
                Corner(h, h, h, M, vel, spin, "p0"),
                Corner(-h, h, h, M, vel, spin, "p1"),
                Corner(h, -h, h, M, vel, spin, "p2"),
                Corner(-h, -h, h, M, vel, spin, "p3"),
                Corner(h, h, -h, M, vel, spin, "p4"),
                Corner(-h, h, -h, M, vel, spin, "p5"),
                Corner(h, -h, -h, M, vel, spin, "p6"),
                Corner(-h, -h, -h, M, vel, spin, "p7"),
            };
            var p8 = new Particle(
                new double[] { 0.0, 0, 0, -5.0 * r },
                Lorentz.FourVelocityFrom3(0, 0, 0),
                new double[] { 0, 0, 0, 1 },
                M, "p8");
            p8.BirthTime = p8.Pos[0];
            particles.Add(p8);
            observerName = "p8";
            dlambda = 100.0;
        }

        public static void RunBlackholeDemo(out List<Particle> particles, out string observerName, out double dlambda)
        {
            var p1 = new Particle(
                new double[] { -1000, 0, 0, 1000 },
                Lorentz.FourVelocityFrom3(0, 0, 0),
                new double[] { 0, 0, 1, 0 },
                100.0, "p1");
            p1.BirthTime = p1.Pos[0];
            var p2 = new Particle(
                new double[] { 0, 0, 0, 0 },
                Lorentz.FourVelocityFrom3(0, 0, -0.1),
                new double[] { 0, 0, 0, 1 },
                5.0, "p2");
            p2.BirthTime = p2.Pos[0];
            particles = new List<Particle> { p1, p2 };
            observerName = "p2";
            dlambda = 1.0;
        }

        public static void DomainTest(out List<Particle> particles, out string observerName, out double dlambda)
        {
            double M = 1.0;
            double r0 = 10.0;
            double vc = Math.Sqrt(M / r0);
            var p1 = new Particle(
                new double[] { 0.0, 0.0, -15.0 * r0, 0.0 },
                Lorentz.FourVelocityFrom3(vc / 2.0, 0, 0),
                new double[] { 0, 0.5, 0, 0 },
                M, "p1");
            p1.BirthTime = p1.Pos[0];
            var p2 = new Particle(
                new double[] { 0, 0, 0, 0 },
                Lorentz.FourVelocityFrom3(0, 0, 0),
                new double[] { 0, -0.4, 0, 0.3 },
                0.1, "p2");
            p2.BirthTime = p2.Pos[0];
            var p3 = new Particle(
                new double[] { 0, 0, 0, 10 },
                Lorentz.FourVelocityFrom3(0, 0, 0),
                new double[] { 0, 0, 0, 1 },
                0.1, "p3");
            p3.BirthTime = p3.Pos[0];
            particles = new List<Particle> { p1, p2, p3 };
            observerName = "p3";
            dlambda = 1.0;
        }

        public static void Test5(out List<Particle> particles, out string observerName, out double dlambda)
        {
            RunExampleDebug(500, 10, 100, 1, out particles, out observerName, out dlambda);
        }

        public static void Initialize(int sceneNumber, out List<Particle> particles, out string observerName, out double dlambda)
        {
            switch (sceneNumber)
            {
                case 1: RunExample(out particles, out observerName, out dlambda); return;
                case 2: RunBlackholeDemo(out particles, out observerName, out dlambda); return;
                case 3: RunCubeDemo(out particles, out observerName, out dlambda); return;
                case 4: DomainTest(out particles, out observerName, out dlambda); return;
                case 5: Test5(out particles, out observerName, out dlambda); return;
                default:
                    throw new Exception("Unknown scene " + sceneNumber + ". Available scenes: 1, 2, 3, 4, 5");
            }
        }
    }
}

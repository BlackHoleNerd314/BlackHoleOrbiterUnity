using System;
using System.Collections.Generic;
using System.Numerics;

namespace BlackHoleOrbiter
{
    public static class Engine
    {
        static BHNode _bhTree;

        public static Complex QuantumRestWave(double[] pos4, double M)
        {
            double B2 = M * pos4[0];
            double A2 = 0.0;
            double B1 = -(Math.Pow(M, 5) * pos4[0] / 2.0);
            double A1 = -Math.Pow(M, 3) * Math.Sqrt(pos4[1] * pos4[1] + pos4[2] * pos4[2] + pos4[3] * pos4[3]);
            double B, A;
            if (Flags.Relativity && Flags.Gravity)
            {
                B = B1 + B2;
                A = A1 + A2;
            }
            else if (Flags.Relativity && !Flags.Gravity)
            {
                B = B2;
                A = A2;
            }
            else if (Flags.Gravity && !Flags.Relativity)
            {
                B = B1;
                A = A1;
            }
            else
            {
                B = 0.0;
                A = 0.0;
            }
            return Complex.Exp(new Complex(A, B));
        }

        static void BindTree(IList<Particle> sources)
        {
            if (sources != null && sources.Count >= 2 && (Flags.Gravity || Flags.Quantum))
                _bhTree = BHNode.Build(sources);
            else
                _bhTree = null;
        }

        static bool EnterTree(IList<Particle> sources)
        {
            if (_bhTree != null)
                return false;
            BindTree(sources);
            return true;
        }

        static void LeaveTree(bool owned)
        {
            if (owned)
                _bhTree = null;
        }

        public static void KerrPair(ISource particle, ISource src, double[] pos4Eps,
            out double[] du, out double[] dj, out Complex psi)
        {
            double[] xRet, uRet, jRet;
            double lamRet;
            src.RetardedPosition(particle.Pos, out xRet, out uRet, out jRet, out lamRet);
            var v3Src = Lorentz.ThreeVelocity(uRet);
            var lambdaTo = Lorentz.BoostFrom3Vel(new double[] { -v3Src[0], -v3Src[1], -v3Src[2] });
            var lambdaFrom = Lorentz.Inverse(lambdaTo);
            var uPart = LA.Mul(lambdaTo, particle.Vel);
            var jPart = LA.Mul(lambdaTo, particle.Spin);
            var dxSrc = LA.Mul(lambdaTo, LA.Sub(particle.Pos, xRet));
            var jSrc = LA.Mul(lambdaTo, jRet);
            var normJ = Lorentz.Normalize4Spin(jSrc);
            double spinA = Math.Sqrt(Math.Max(Lorentz.Interval(jSrc), 1e-14));
            double[] spinUnit;
            if (spinA > 1e-14)
                spinUnit = new double[] { normJ[1], normJ[2], normJ[3] };
            else
                spinUnit = new double[] { 0.0, 0.0, 1.0 };
            double[,] Rto, Rfrom;
            Lorentz.RotationToAlignSpin(spinUnit, out Rto, out Rfrom);
            var qDxSrc = LA.Mul(lambdaTo, LA.Sub(LA.Add(particle.Pos, pos4Eps), xRet));
            var dxRot = LA.Mul(Rto, dxSrc);
            var uRot = LA.Mul(Rto, uPart);
            var jRot = LA.Mul(Rto, jPart);
            var qDxRot = LA.Mul(Rto, qDxSrc);
            psi = QuantumRestWave(qDxRot, src.Mass);
            var xRel = new double[] { dxRot[1], dxRot[2], dxRot[3] };
            var uRot0 = LA.Scale(LA.Mul(LA.Metric(), uRot), -1.0);
            var jRot0 = LA.Mul(LA.Metric(), jRot);
            var gamma = KerrSchild.Christoffel(xRel, src.Mass, spinA);
            var duRot = KerrSchild.GeodesicAcceleration(uRot0, gamma);
            var djRot = KerrSchild.GeodesicSpinTransport(jRot0, uRot0, gamma);
            du = LA.Mul(lambdaFrom, LA.Mul(Rfrom, duRot));
            dj = LA.Mul(lambdaFrom, LA.Mul(Rfrom, djRot));
        }

        public static void AccelerationAndQuantumWave(Particle particle, IList<Particle> sources, double[] pos4Eps,
            out double[] duTotal, out double[] djTotal, out Complex psi)
        {
            if (_bhTree != null)
            {
                duTotal = LA.V4();
                djTotal = LA.V4();
                psi = Complex.Zero;
                _bhTree.Kerr(particle, pos4Eps, duTotal, djTotal, ref psi);
                return;
            }
            duTotal = LA.V4();
            djTotal = LA.V4();
            psi = Complex.Zero;
            if (sources == null)
                return;
            for (int i = 0; i < sources.Count; i++)
            {
                double[] du, dj;
                Complex p;
                KerrPair(particle, sources[i], pos4Eps, out du, out dj, out p);
                for (int k = 0; k < 4; k++)
                {
                    duTotal[k] += du[k];
                    djTotal[k] += dj[k];
                }
                psi += p;
            }
        }

        public static double[] QuantumPath(Particle particle, IList<Particle> sources, double M)
        {
            double[] du, dj;
            Complex psi0, psiT, psiX, psiY, psiZ;
            AccelerationAndQuantumWave(particle, sources, new double[] { 0, 0, 0, 0 }, out du, out dj, out psi0);
            AccelerationAndQuantumWave(particle, sources, new double[] { 1, 0, 0, 0 }, out du, out dj, out psiT);
            AccelerationAndQuantumWave(particle, sources, new double[] { 0, 1, 0, 0 }, out du, out dj, out psiX);
            AccelerationAndQuantumWave(particle, sources, new double[] { 0, 0, 1, 0 }, out du, out dj, out psiY);
            AccelerationAndQuantumWave(particle, sources, new double[] { 0, 0, 0, 1 }, out du, out dj, out psiZ);
            var dpsi = new Complex[4];
            dpsi[0] = psiT - psi0;
            dpsi[1] = psiX - psi0;
            dpsi[2] = psiY - psi0;
            dpsi[3] = psiZ - psi0;
            Complex denom = M * (psi0 + 1.0);
            // phase = (-metric @ Dpsi) / (M * (Psi0 + 1))
            // metric @ Dpsi = (-d0, d1, d2, d3), so -metric @ Dpsi = (d0, -d1, -d2, -d3)
            var phase = new Complex[4];
            phase[0] = dpsi[0] / denom;
            phase[1] = -dpsi[1] / denom;
            phase[2] = -dpsi[2] / denom;
            phase[3] = -dpsi[3] / denom;
            var result = new double[4];
            for (int k = 0; k < 4; k++)
                result[k] = phase[k].Imaginary + phase[k].Real;
            return result;
        }

        public static double[] QuantumNoise(Particle particle, double dlambda)
        {
            double M = particle.Mass;
            double dr = Math.Sqrt(dlambda / M);
            var deltaX = LA.V4();
            deltaX[1] = PyRandom.Normal() * dr;
            deltaX[2] = PyRandom.Normal() * dr;
            deltaX[3] = PyRandom.Normal() * dr;
            var v3 = Lorentz.ThreeVelocity(particle.Vel);
            double[,] lambda;
            if (Flags.Relativity)
                lambda = Lorentz.BoostFrom3Vel(v3);
            else
                lambda = LA.Eye();
            return LA.Mul(lambda, deltaX);
        }

        public static double[] FlattenQuantumVelocity(double[] vel4, double[] qVel4, double dlambda)
        {
            var v3 = Lorentz.ThreeVelocity(vel4);
            double[,] lambdaTo;
            if (Flags.Relativity)
                lambdaTo = Lorentz.BoostFrom3Vel(new double[] { -v3[0], -v3[1], -v3[2] });
            else
                lambdaTo = LA.Eye();
            var qRest = LA.Mul(lambdaTo, qVel4);
            var rest = LA.Mul(lambdaTo, vel4);
            qRest[0] = 0.0;
            return LA.Scale(LA.Mul(Lorentz.Inverse(lambdaTo), LA.Add(qRest, rest)), dlambda);
        }

        static double MotionScale(double[] du, double[] dj)
        {
            double scale = LA.Norm(du);
            if (dj != null)
                scale = Math.Max(scale, LA.Norm(dj));
            return scale;
        }

        public static double ChooseDlambda(Particle particle, double dlambda, double[] du, double[] dj)
        {
            double ceiling = dlambda;
            if (ceiling <= 0.0)
            {
                particle.Dlambda = ceiling;
                return ceiling;
            }
            double acc = MotionScale(du, dj);
            double floor = ceiling * Flags.DlambdaFloorFrac;
            double target;
            if (acc < 1e-18)
                target = ceiling;
            else
            {
                target = Flags.AccelStep / acc;
                if (target < floor)
                    target = floor;
                if (target > ceiling)
                    target = ceiling;
            }
            double? prev = particle.Dlambda;
            double step;
            if (!prev.HasValue || prev.Value <= 0.0 || target < prev.Value)
                step = target;
            else
                step = Math.Min(target, prev.Value * Flags.DlambdaGrow);
            particle.Dlambda = step;
            return step;
        }

        public static void EulerStep(Particle particle, double dlambda, IList<Particle> sources)
        {
            bool owned = EnterTree(sources);
            try
            {
                if (Flags.Gravity)
                {
                    double[] du, dj;
                    Complex psi;
                    AccelerationAndQuantumWave(particle, sources, new double[4], out du, out dj, out psi);
                    dlambda = ChooseDlambda(particle, dlambda, du, dj);
                    particle.Vel = LA.Add(particle.Vel, LA.Scale(du, dlambda));
                    particle.Spin = LA.Add(particle.Spin, LA.Scale(dj, dlambda));
                }
                else
                    particle.Dlambda = dlambda;
                if (Flags.Quantum)
                {
                    var qVel = QuantumPath(particle, sources, particle.Mass);
                    var dx4 = FlattenQuantumVelocity(particle.Vel, qVel, dlambda);
                    var dX4 = LA.Add(dx4, QuantumNoise(particle, dlambda));
                    LA.AddInPlace(particle.Pos, dX4);
                }
                else
                    LA.AddInPlace(particle.Pos, LA.Scale(particle.Vel, dlambda));
                particle.ProperTime += dlambda;
                particle.Record();
            }
            finally
            {
                LeaveTree(owned);
            }
        }

        public delegate void Integrator(Particle particle, double dlambda, IList<Particle> sources);

        public static void AdvanceToCoordTime(Particle particle, double tTarget, double dlambda,
            IList<Particle> sources, Integrator integrator = null)
        {
            if (integrator == null)
                integrator = EulerStep;
            bool owned = EnterTree(sources);
            try
            {
                while (particle.CoordTime < tTarget)
                    integrator(particle, dlambda, sources);
            }
            finally
            {
                LeaveTree(owned);
            }
        }

        public static List<ViewEvent> BuildObserverView(Particle observer, IList<Particle> particles, IList<Particle> ghosts)
        {
            if (ghosts == null)
                ghosts = new List<Particle>();
            var xObs = LA.Copy(observer.Pos);
            var uObs = LA.Copy(observer.Vel);
            double[,] lambdaTo;
            List<Particle> candidates;
            if (Flags.Relativity)
            {
                var v3 = Lorentz.ThreeVelocity(uObs);
                lambdaTo = Lorentz.BoostFrom3Vel(new double[] { -v3[0], -v3[1], -v3[2] });
                candidates = new List<Particle>(particles.Count + ghosts.Count);
                for (int i = 0; i < particles.Count; i++)
                    candidates.Add(particles[i]);
                for (int i = 0; i < ghosts.Count; i++)
                    candidates.Add(ghosts[i]);
            }
            else
            {
                lambdaTo = LA.Eye();
                candidates = new List<Particle>(particles);
            }
            var events = new List<ViewEvent>();
            for (int i = 0; i < candidates.Count; i++)
            {
                var src = candidates[i];
                if (object.ReferenceEquals(src, observer))
                    continue;
                double[] xRet, uRet, jRet;
                double lamRet;
                double tRet;
                if (Flags.Relativity)
                {
                    src.RetardedPosition(xObs, out xRet, out uRet, out jRet, out lamRet);
                    tRet = xRet[0];
                    if (src.BirthTime.HasValue)
                    {
                        if (tRet < src.BirthTime.Value + 1e-8)
                            continue;
                        if (Math.Abs(tRet - src.CacheTMin) < 1e-8)
                            continue;
                    }
                    if (src.DeathTime.HasValue)
                    {
                        if (tRet >= src.DeathTime.Value - 1e-6)
                            continue;
                        if (tRet >= src.CacheTMax - 1e-6)
                            continue;
                    }
                }
                else
                {
                    xRet = src.Pos;
                    uRet = src.Vel;
                    jRet = src.Spin;
                    lamRet = xObs[0];
                    tRet = lamRet;
                }
                var dxLab = LA.Sub(xRet, xObs);
                var ev = new ViewEvent();
                ev.Name = src.Name;
                ev.X4Obs = LA.Mul(lambdaTo, dxLab);
                ev.V4Obs = LA.Mul(lambdaTo, uRet);
                ev.J4Obs = LA.Mul(lambdaTo, jRet);
                ev.LambdaSrcRet = lamRet;
                ev.SrcMass = src.Mass;
                ev.IsGhost = src.IsGhost;
                ev.DeathTime = src.DeathTime;
                ev.TRet = tRet;
                events.Add(ev);
            }
            return events;
        }

        public static double[] NewtonianGravity(Particle particle, IList<Particle> sources)
        {
            if (_bhTree != null)
                return _bhTree.Newton(particle);
            var duTotal = LA.V4();
            if (sources == null)
                return duTotal;
            for (int i = 0; i < sources.Count; i++)
            {
                var src = sources[i];
                double dx = particle.Pos[1] - src.Pos[1];
                double dy = particle.Pos[2] - src.Pos[2];
                double dz = particle.Pos[3] - src.Pos[3];
                double r = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                double inv = src.Mass / (r * r * r);
                duTotal[1] += -inv * dx;
                duTotal[2] += -inv * dy;
                duTotal[3] += -inv * dz;
            }
            return duTotal;
        }

        public static void NewtonStep(Particle particle, IList<Particle> sources, double dlambda)
        {
            bool owned = EnterTree(sources);
            try
            {
                if (Flags.Gravity)
                {
                    var du = NewtonianGravity(particle, sources);
                    dlambda = ChooseDlambda(particle, dlambda, du, null);
                    particle.Vel = LA.Add(particle.Vel, LA.Scale(du, dlambda));
                }
                else
                    particle.Dlambda = dlambda;
                particle.Vel[0] = 1.0;
                if (Flags.Quantum)
                {
                    var qVel = QuantumPath(particle, sources, particle.Mass);
                    var dx4 = FlattenQuantumVelocity(particle.Vel, qVel, dlambda);
                    var dX4 = LA.Add(dx4, QuantumNoise(particle, dlambda));
                    LA.AddInPlace(particle.Pos, dX4);
                }
                else
                    particle.Pos = LA.Add(particle.Pos, LA.Scale(particle.Vel, dlambda));
                particle.ProperTime += dlambda;
                particle.Pos[0] = particle.ProperTime;
            }
            finally
            {
                LeaveTree(owned);
            }
        }

        public static void NewtonIntegrator(Particle particle, double dlambda, IList<Particle> sources)
        {
            NewtonStep(particle, sources, dlambda);
        }

        public static void RebaseNewtonianObserver(IList<Particle> particles, string observerName)
        {
            Particle observer = null;
            for (int i = 0; i < particles.Count; i++)
                if (particles[i].Name == observerName)
                    observer = particles[i];
            var v3 = new double[] { observer.Vel[1], observer.Vel[2], observer.Vel[3] };
            var x3 = new double[] { observer.Pos[1], observer.Pos[2], observer.Pos[3] };
            for (int i = 0; i < particles.Count; i++)
            {
                var p = particles[i];
                p.Vel[1] -= v3[0];
                p.Vel[2] -= v3[1];
                p.Vel[3] -= v3[2];
                p.Pos[1] -= x3[0];
                p.Pos[2] -= x3[1];
                p.Pos[3] -= x3[2];
                p.Vel[0] = 1.0;
                p.Pos[0] = observer.Pos[0];
            }
            observer.Vel = new double[] { 1, 0, 0, 0 };
            observer.Pos[1] = 0;
            observer.Pos[2] = 0;
            observer.Pos[3] = 0;
        }

        public static List<ViewEvent> RunNBodyStep(List<Particle> particles, List<Particle> ghosts,
            ref string observerName, double dlambda, out double tTarget)
        {
            Particle observer = null;
            for (int i = 0; i < particles.Count; i++)
                if (particles[i].Name == observerName)
                    observer = particles[i];
            var others = new List<Particle>();
            for (int i = 0; i < particles.Count; i++)
                if (!object.ReferenceEquals(particles[i], observer))
                    others.Add(particles[i]);
            if (Flags.Relativity)
            {
                EulerStep(observer, dlambda, others);
                tTarget = observer.CoordTime;
                for (int i = 0; i < others.Count; i++)
                {
                    var p = others[i];
                    var srcs = new List<Particle>();
                    for (int j = 0; j < particles.Count; j++)
                        if (!object.ReferenceEquals(particles[j], p))
                            srcs.Add(particles[j]);
                    AdvanceToCoordTime(p, tTarget, dlambda, srcs);
                }
            }
            else
            {
                NewtonStep(observer, others, dlambda);
                tTarget = observer.CoordTime + dlambda;
                for (int i = 0; i < particles.Count; i++)
                {
                    var p = particles[i];
                    var srcs = new List<Particle>();
                    for (int j = 0; j < particles.Count; j++)
                        if (!object.ReferenceEquals(particles[j], p))
                            srcs.Add(particles[j]);
                    AdvanceToCoordTime(p, tTarget, dlambda, srcs, NewtonIntegrator);
                }
            }
            var view = BuildObserverView(observer, particles, ghosts);
            tTarget = observer.CoordTime;
            return view;
        }

        public static Particle RebindObserver(Particle observer, IList<Particle> particles)
        {
            for (int i = 0; i < particles.Count; i++)
                if (object.ReferenceEquals(particles[i], observer))
                    return observer;
            for (int i = 0; i < particles.Count; i++)
                if (particles[i].ParentIds.Contains(observer.Name))
                    return particles[i];
            Particle best = particles[0];
            double bestD = double.MaxValue;
            for (int i = 0; i < particles.Count; i++)
            {
                double d = LA.Norm(LA.Sub(particles[i].Pos, observer.Pos));
                if (d < bestD)
                {
                    bestD = d;
                    best = particles[i];
                }
            }
            return best;
        }

        public static double RelativeKsR(Particle pObs, Particle pSrc)
        {
            double[] xRet, uRet, jRet;
            double lam;
            pSrc.RetardedPosition(LA.Copy(pObs.Pos), out xRet, out uRet, out jRet, out lam);
            var v3 = Lorentz.ThreeVelocity(uRet);
            var lambdaTo = Lorentz.BoostFrom3Vel(new double[] { -v3[0], -v3[1], -v3[2] });
            var dxSrc = LA.Mul(lambdaTo, LA.Sub(pObs.Pos, xRet));
            var jSrc = LA.Mul(lambdaTo, jRet);
            double spinA = Math.Sqrt(Math.Max(Lorentz.Interval(jSrc), 1e-14));
            double[] spinUnit;
            if (spinA > 1e-14)
            {
                var normJ = Lorentz.Normalize4Spin(jSrc);
                spinUnit = new double[] { normJ[1], normJ[2], normJ[3] };
            }
            else
                spinUnit = new double[] { 0.0, 0.0, 1.0 };
            double[,] Rto, Rfrom;
            Lorentz.RotationToAlignSpin(spinUnit, out Rto, out Rfrom);
            var dxRot = LA.Mul(Rto, dxSrc);
            return KerrSchild.KsR(spinA, dxRot[1], dxRot[2], dxRot[3]);
        }

        public static bool IsSingularity(Particle p1, Particle p2, double eps = 1.0)
        {
            double r12 = RelativeKsR(p1, p2);
            double r21 = RelativeKsR(p2, p1);
            return Math.Min(r12, r21) < eps;
        }

        public static double[] RenormViaTetrad(double[] vLab, Particle src, double[] obsPos)
        {
            var v3 = Lorentz.ThreeVelocity(src.Vel);
            var lambdaTo = Lorentz.BoostFrom3Vel(new double[] { -v3[0], -v3[1], -v3[2] });
            var lambdaFrom = Lorentz.Inverse(lambdaTo);
            var vSrc = LA.Mul(lambdaTo, vLab);
            var dxSrc = LA.Mul(lambdaTo, LA.Sub(obsPos, src.Pos));
            var jSrc = LA.Mul(lambdaTo, src.Spin);
            double spinA = Math.Sqrt(Math.Max(Lorentz.Interval(jSrc), 1e-14));
            double[] spinUnit;
            if (spinA > 1e-14)
            {
                var normJ = Lorentz.Normalize4Spin(jSrc);
                spinUnit = new double[] { normJ[1], normJ[2], normJ[3] };
            }
            else
                spinUnit = new double[] { 0.0, 0.0, 1.0 };
            double[,] Rto, Rfrom;
            Lorentz.RotationToAlignSpin(spinUnit, out Rto, out Rfrom);
            var vRot = LA.Mul(Rto, vSrc);
            var dxRot = LA.Mul(Rto, dxSrc);
            var xRel = new double[] { dxRot[1], dxRot[2], dxRot[3] };
            var e = KerrSchild.TetradRestframe(src.Mass, spinA, xRel);
            var eMap = LA.Transpose(e);
            var vLocal = LA.Mul(eMap, vRot);
            var vSrcFrame = LA.Mul(Rfrom, vLocal);
            return LA.Mul(lambdaFrom, vSrcFrame);
        }

        public static Particle MergeParticlesTetrad(Particle p1, Particle p2)
        {
            var P1 = LA.Scale(p1.Vel, p1.Mass);
            var P2 = LA.Scale(p2.Vel, p2.Mass);
            var J1 = LA.Scale(LA.Copy(p1.Spin), p1.Mass);
            var J2 = LA.Scale(LA.Copy(p2.Spin), p2.Mass);
            var P1r = RenormViaTetrad(P1, p2, p1.Pos);
            var J1r = RenormViaTetrad(J1, p2, p1.Pos);
            var P2r = RenormViaTetrad(P2, p1, p2.Pos);
            var J2r = RenormViaTetrad(J2, p1, p2.Pos);
            var Pnew = LA.Add(P1r, P2r);
            double mNew = Math.Sqrt(Math.Max(-Lorentz.Interval(Pnew), 1e-14));
            var uNew = LA.Scale(Pnew, 1.0 / mNew);
            var X3 = LA.Sub(p1.Pos, p2.Pos);
            var P3 = LA.Sub(LA.Scale(p1.Vel, p1.Mass), LA.Scale(p2.Vel, p2.Mass));
            var v3 = Lorentz.ThreeVelocity(uNew);
            var lambdaTo = Lorentz.BoostFrom3Vel(new double[] { -v3[0], -v3[1], -v3[2] });
            var X0 = LA.Mul(lambdaTo, X3);
            var P0 = LA.Mul(lambdaTo, P3);
            var J3rest = new double[]
            {
                0.0,
                P0[2] * X0[3] - X0[2] * P0[3],
                P0[3] * X0[1] - X0[3] * P0[1],
                P0[1] * X0[2] - X0[1] * P0[2]
            };
            var J3 = LA.Mul(Lorentz.Inverse(lambdaTo), J3rest);
            var Jnew = LA.Scale(LA.Add(LA.Add(J1r, J2r), J3), 1.0 / mNew);
            var xNew = LA.Scale(LA.Add(LA.Scale(p1.Pos, p1.Mass), LA.Scale(p2.Pos, p2.Mass)), 1.0 / (p1.Mass + p2.Mass));
            var merged = new Particle(xNew, uNew, Jnew, mNew, p1.Name + "+" + p2.Name);
            merged.ParentIds = new List<string> { p1.Name, p2.Name };
            p1.Children.Add(merged);
            p2.Children.Add(merged);
            return merged;
        }

        public static double HorizonRadius(Particle p)
        {
            return 2.0 * p.Mass;
        }

        public static bool CheckMergerCondition(Particle p1, Particle p2)
        {
            double dx = p1.Pos[1] - p2.Pos[1];
            double dy = p1.Pos[2] - p2.Pos[2];
            double dz = p1.Pos[3] - p2.Pos[3];
            double r12 = Math.Sqrt(dx * dx + dy * dy + dz * dz);
            return r12 <= (HorizonRadius(p1) + HorizonRadius(p2));
        }

        public static void ApplyMergers(ref List<Particle> particles, ref List<Particle> ghosts,
            double dlambdaPlunge = 1.0, int maxPlungeSteps = 2000)
        {
            var newLive = new List<Particle>();
            var newGhosts = new List<Particle>(ghosts);
            var skip = new HashSet<int>();
            for (int i = 0; i < particles.Count; i++)
            {
                if (skip.Contains(i))
                    continue;
                var p1 = particles[i];
                bool merged = false;
                for (int j = 0; j < particles.Count; j++)
                {
                    if (j <= i || skip.Contains(j))
                        continue;
                    var p2 = particles[j];
                    if (!CheckMergerCondition(p1, p2))
                        continue;
                    bool singularityHit = false;
                    for (int step = 0; step < maxPlungeSteps; step++)
                    {
                        if (IsSingularity(p1, p2))
                        {
                            singularityHit = true;
                            break;
                        }
                        int len1 = 0, len2 = 0;
                        bool lens = false;
                        try
                        {
                            len1 = p1.Cache.N;
                            len2 = p2.Cache.N;
                            lens = true;
                            EulerStep(p1, dlambdaPlunge, new List<Particle> { p2 });
                            EulerStep(p2, dlambdaPlunge, new List<Particle> { p1 });
                            double dx = p1.Pos[1] - p2.Pos[1];
                            double dy = p1.Pos[2] - p2.Pos[2];
                            double dz = p1.Pos[3] - p2.Pos[3];
                            double dist = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                            if (dist > (p1.Mass + p2.Mass) ||
                                Math.Abs(p1.Vel[0]) > 100 || Math.Abs(p2.Vel[0]) > 100 ||
                                !LA.AllFinite(p1.Pos) || !LA.AllFinite(p2.Pos))
                            {
                                p1.Cache.Truncate(len1);
                                p2.Cache.Truncate(len2);
                                if (len1 > 0)
                                {
                                    double[] pos, vel, spin;
                                    double lam;
                                    p1.Cache.CopyState(-1, out pos, out vel, out spin, out lam);
                                    p1.Pos = pos;
                                    p1.Vel = vel;
                                    p1.Spin = spin;
                                    p1.ProperTime = lam;
                                }
                                if (len2 > 0)
                                {
                                    double[] pos, vel, spin;
                                    double lam;
                                    p2.Cache.CopyState(-1, out pos, out vel, out spin, out lam);
                                    p2.Pos = pos;
                                    p2.Vel = vel;
                                    p2.Spin = spin;
                                    p2.ProperTime = lam;
                                }
                                singularityHit = true;
                                break;
                            }
                        }
                        catch (Exception)
                        {
                            if (lens)
                            {
                                p1.Cache.Truncate(len1);
                                p2.Cache.Truncate(len2);
                            }
                            singularityHit = true;
                            break;
                        }
                    }
                    if (!singularityHit)
                        singularityHit = true;
                    double tMerge = Math.Max(p1.CoordTime, p2.CoordTime);
                    var mergedP = MergeParticlesTetrad(p1, p2);
                    mergedP.BirthTime = tMerge;
                    p1.DeathTime = tMerge;
                    p2.DeathTime = tMerge;
                    p1.IsGhost = true;
                    p2.IsGhost = true;
                    newGhosts.Add(p1);
                    newGhosts.Add(p2);
                    newLive.Add(mergedP);
                    skip.Add(i);
                    skip.Add(j);
                    merged = true;
                    break;
                }
                if (!merged)
                {
                    if (!p1.IsGhost)
                        newLive.Add(p1);
                }
            }
            particles = newLive;
            ghosts = newGhosts;
        }

        public static List<Particle> PruneGhosts(List<Particle> ghosts, Particle observer)
        {
            var alive = new List<Particle>();
            var xObs = observer.Pos;
            for (int i = 0; i < ghosts.Count; i++)
            {
                var g = ghosts[i];
                if (!g.DeathTime.HasValue)
                {
                    alive.Add(g);
                    continue;
                }
                if (g.CacheTMax < g.DeathTime.Value - 1e-6)
                {
                    alive.Add(g);
                    continue;
                }
                double[] xRet, u, j;
                double lam;
                g.RetardedPosition(xObs, out xRet, out u, out j, out lam);
                double tRet = xRet[0];
                if (tRet < g.DeathTime.Value - 1e-6 && tRet < g.CacheTMax - 1e-6)
                    alive.Add(g);
            }
            return alive;
        }

        public static double[,] CompositeTransform(Particle observer)
        {
            var v3 = Lorentz.ThreeVelocity(observer.Vel);
            return Lorentz.BoostFrom3Vel(new double[] { -v3[0], -v3[1], -v3[2] });
        }

        public static void RebaseCaches(List<Particle> particles, List<Particle> ghosts, string observerName, bool reinitObserverSpin = true)
        {
            Particle observer = null;
            for (int i = 0; i < particles.Count; i++)
                if (particles[i].Name == observerName)
                    observer = particles[i];
            if (observer == null)
                throw new Exception("Observer '" + observerName + "' not found in particles");
            var xObs = LA.Copy(observer.Pos);
            var L = CompositeTransform(observer);
            var all = new List<Particle>(particles.Count + ghosts.Count);
            all.AddRange(particles);
            all.AddRange(ghosts);
            for (int i = 0; i < all.Count; i++)
            {
                var body = all[i];
                if (!body.Cache.HasRows)
                    continue;
                body.Cache.TransformInPlace(L, xObs);
                int last = body.Cache.N - 1;
                double[] pos, vel, spin;
                double lam;
                body.Cache.CopyState(last, out pos, out vel, out spin, out lam);
                body.Pos = pos;
                body.Vel = vel;
                body.Spin = spin;
                body.ProperTime = lam;
                if (body.BirthTime.HasValue)
                    body.BirthTime = body.Cache.TAt(0);
                if (body.DeathTime.HasValue)
                    body.DeathTime = body.Cache.TAt(last);
            }
            observer.Pos = new double[] { 0, 0, 0, 0 };
            observer.Vel = new double[] { 1, 0, 0, 0 };
            if (reinitObserverSpin)
                observer.Spin = Lorentz.InitializeSpinVector(LA.Copy(observer.Spin), observer.Vel);
            observer.ProperTime = 0.0;
            observer.BirthTime = 0.0;
            if (observer.Cache.HasRows)
                observer.Cache.Write(-1, observer.Pos, observer.Vel, observer.Spin, observer.ProperTime, 0.0);
        }

        public static void ResetScale(List<Particle> particles, List<Particle> ghosts, string observerName,
            double[,] R0, double T, double R, double M)
        {
            Particle observer = null;
            for (int i = 0; i < particles.Count; i++)
                if (particles[i].Name == observerName)
                    observer = particles[i];
            var view = BuildObserverView(observer, particles, ghosts);
            for (int i = 0; i < particles.Count; i++)
                particles[i].Cache.Clear();
            for (int i = 0; i < ghosts.Count; i++)
                ghosts[i].Cache.Clear();
            var byName = new Dictionary<string, ViewEvent>();
            for (int i = 0; i < view.Count; i++)
                byName[view[i].Name] = view[i];
            var both = new List<Particle>(particles);
            both.AddRange(ghosts);
            for (int i = 0; i < both.Count; i++)
            {
                var p = both[i];
                if (object.ReferenceEquals(p, observer))
                    continue;
                ViewEvent ev;
                if (!byName.TryGetValue(p.Name, out ev))
                    continue;
                var pos = LA.Mul(R0, ev.X4Obs);
                var vel = LA.Mul(R0, ev.V4Obs);
                var spin = LA.Mul(R0, ev.J4Obs);
                double mass = ev.SrcMass;
                pos[1] *= R;
                pos[2] *= R;
                pos[3] *= R;
                vel[1] *= R / T;
                vel[2] *= R / T;
                vel[3] *= R / T;
                spin[0] *= (R * R / T);
                pos[0] *= T;
                spin[1] *= R;
                spin[2] *= R;
                spin[3] *= R;
                mass *= M;
                p.Pos = pos;
                p.Vel = vel;
                p.Spin = spin;
                p.Mass = mass;
                p.ProperTime = 0.0;
                p.Pos[0] = -LA.Norm(new double[] { p.Pos[1], p.Pos[2], p.Pos[3] });
                p.BirthTime = p.Pos[0];
                p.Spin = Lorentz.InitializeSpinVector(p.Spin, p.Vel);
            }
            observer.Pos = new double[] { 0, 0, 0, 0 };
            observer.Vel = new double[] { 1, 0, 0, 0 };
            observer.Spin = Lorentz.InitializeSpinVector(new double[4], observer.Vel);
            observer.ProperTime = 0.0;
            observer.BirthTime = 0.0;
            for (int i = 0; i < particles.Count; i++)
                particles[i].Record();
            for (int i = 0; i < ghosts.Count; i++)
                ghosts[i].Record();
        }
    }
}

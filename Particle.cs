using System;
using System.Collections.Generic;

namespace BlackHoleOrbiter
{
    public interface ISource
    {
        string Name { get; }
        double Mass { get; }
        double[] Pos { get; }
        double[] Vel { get; }
        double[] Spin { get; }
        void RetardedPosition(double[] observerPos4, out double[] pos, out double[] vel, out double[] spin, out double lam);
    }

    public class Particle : ISource
    {
        public double[] Pos;
        public double[] Vel;
        public double[] Spin;
        public double Mass;
        public string Name;
        public double ProperTime;
        public TrajectoryCache Cache;
        public List<string> ParentIds = new List<string>();
        public List<Particle> Children = new List<Particle>();
        public double? BirthTime;
        public double? DeathTime;
        public bool IsGhost;
        public double? Dlambda;

        public Particle(double[] pos4, double[] vel4, double[] spin4, double mass, string name = "")
        {
            Pos = LA.Copy(pos4);
            Vel = Lorentz.Normalize4Velocity(LA.Copy(vel4));
            Spin = Lorentz.InitializeSpinVector(LA.Copy(spin4), Vel);
            Mass = mass;
            Name = name;
            ProperTime = 0.0;
            Cache = new TrajectoryCache();
            Cache.Append(Pos, Vel, Spin, ProperTime);
        }

        double[] ISource.Pos { get { return Pos; } }
        double[] ISource.Vel { get { return Vel; } }
        double[] ISource.Spin { get { return Spin; } }
        double ISource.Mass { get { return Mass; } }
        string ISource.Name { get { return Name; } }

        public double CoordTime { get { return Pos[0]; } }

        public double CacheTMin { get { return Cache.TAt(0); } }
        public double CacheTMax { get { return Cache.TAt(Cache.N - 1); } }

        public void Record()
        {
            Cache.Append(Pos, Vel, Spin, ProperTime);
        }

        public void InterpolateAt(double tQuery, out double[] pos, out double[] vel, out double[] spin, out double lam)
        {
            Cache.InterpolateAt(tQuery, out pos, out vel, out spin, out lam);
        }

        public void RetardedPosition(double[] observerPos4, out double[] pos, out double[] vel, out double[] spin, out double lam)
        {
            double tObs = observerPos4[0];
            double xObs0 = observerPos4[1];
            double xObs1 = observerPos4[2];
            double xObs2 = observerPos4[3];
            double tLo = CacheTMin;
            double tHi = Math.Min(CacheTMax, tObs);
            if (tHi <= tLo)
            {
                Cache.CopyState(0, out pos, out vel, out spin, out lam);
                return;
            }

            double Residual(double tRet)
            {
                var posR = Cache.PositionAt(tRet);
                double dx = posR[1] - xObs0;
                double dy = posR[2] - xObs1;
                double dz = posR[3] - xObs2;
                double dist = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                return (tObs - tRet) - dist;
            }

            double fLo = Residual(tLo);
            double fHi = Residual(tHi);
            double tRetOut;
            if (fLo * fHi > 0.0)
            {
                tRetOut = Math.Abs(fLo) < Math.Abs(fHi) ? tLo : tHi;
            }
            else
            {
                for (int iter = 0; iter < 64; iter++)
                {
                    double tMid = 0.5 * (tLo + tHi);
                    double fMid = Residual(tMid);
                    if (Math.Abs(fMid) < 1e-10)
                        break;
                    if (fLo * fMid <= 0.0)
                    {
                        tHi = tMid;
                        fHi = fMid;
                    }
                    else
                    {
                        tLo = tMid;
                        fLo = fMid;
                    }
                }
                tRetOut = 0.5 * (tLo + tHi);
            }
            InterpolateAt(tRetOut, out pos, out vel, out spin, out lam);
        }
    }

    public class ViewEvent
    {
        public string Name;
        public double[] X4Obs;
        public double[] V4Obs;
        public double[] J4Obs;
        public double LambdaSrcRet;
        public double SrcMass;
        public bool IsGhost;
        public double? DeathTime;
        public double TRet;
    }
}

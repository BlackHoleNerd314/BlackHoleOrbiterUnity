using System;
using System.Collections.Generic;
using UnityEngine;

namespace BlackHoleOrbiter
{
    /// <summary>
    /// Unity is the renderer. The simulation is <see cref="Engine"/>, a line-by-line
    /// port of BlackHoleOrbiter.py (Erik Jorgensen, 12/17/2026).
    /// One engine step per Update. The camera stays pinned at the origin.
    /// Spheres are placed only from view events (R0 @ x4_obs), never from
    /// particle coordinate positions. Sphere world-radius equals mass.
    /// </summary>
    [DisallowMultipleComponent]
    [RequireComponent(typeof(Camera))]
    [AddComponentMenu("Black Hole Orbiter/Driver")]
    public class BlackHoleOrbiterDriver : MonoBehaviour
    {
        static readonly double SemitoneUp = Math.Pow(2.0, 1.0 / 12.0);
        static readonly double SemitoneDown = Math.Pow(0.5, 1.0 / 12.0);

        [Header("Domain (CGH)")]
        [Tooltip("Relativistic retarded Kerr-Schild. Off = Newtonian, and view events use current positions.")]
        public bool relativity = true;

        [Tooltip("Gravity. Off = no Christoffel (or Newtonian) acceleration.")]
        public bool gravity = true;

        [Tooltip("Bohmian / osmotic path plus Nelson noise. Off = classical.")]
        public bool quantum = true;

        [Header("Renderer")]
        [Tooltip("Optional sphere mesh. Empty = Unity built-in sphere. Colliders and rigidbodies are stripped. Unity does not simulate these bodies.")]
        public GameObject spherePrefab;

        [Tooltip("Mesh radius at localScale 1. Unity's built-in sphere is 0.5. World radius is the particle mass, not a screen-space mass/distance hack.")]
        public double sphereMeshRadius = 0.5;

        List<Particle> particles = new List<Particle>();
        List<Particle> ghosts = new List<Particle>();
        string observerName;
        double dlambda;
        Particle observer;

        double[] wBody = new double[3];
        double[] X = new double[] { 1.0, 0.0, 0.0 };
        double[] Y = new double[] { 0.0, 0.0, 1.0 };
        double[] Z = new double[] { 0.0, 1.0, 0.0 };
        double[,] R0;
        double boostStrength = 0.06;
        double rotStrength = 0.001;
        Dictionary<string, double> prevLambdas = new Dictionary<string, double>();

        readonly List<GameObject> pool = new List<GameObject>();
        Material viewMaterial;
        MaterialPropertyBlock colorBlock;

        bool menuActive;
        string menuText = "";
        string menuMessage = "Type a scene number, then press Enter.";

        void Awake()
        {
            SyncFlags();
            var cam = GetComponent<Camera>();
            cam.orthographic = false;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Color.black;
            cam.nearClipPlane = 0.01f;
            cam.farClipPlane = 1e8f;
            cam.fieldOfView = (float)(2.0 * Math.Atan(240.0 / 540.0) * (180.0 / Math.PI));
            Application.targetFrameRate = 60;
            QualitySettings.vSyncCount = 0;
            Pin();
        }

        void Start()
        {
            R0 = LA.Eye();
            LoadScene(1);
        }

        void Update()
        {
            SyncFlags();
            Pin();
            if (menuActive)
            {
                HandleMenuKeys();
                return;
            }
            if (Input.GetKeyDown(KeyCode.F1))
            {
                menuActive = true;
                menuText = "";
                menuMessage = "Type a scene number, then press Enter.";
                return;
            }
            StepAndRender();
            Pin();
        }

        void SyncFlags()
        {
            Flags.Relativity = relativity;
            Flags.Gravity = gravity;
            Flags.Quantum = quantum;
        }

        void Pin()
        {
            transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            transform.localScale = Vector3.one;
        }

        void LoadScene(int sceneNumber)
        {
            List<Particle> next;
            string name;
            double step;
            Scenes.Initialize(sceneNumber, out next, out name, out step);
            Particle found = FindByName(next, name);
            if (found == null)
                throw new Exception(
                    "Scene " + sceneNumber + " names '" + name +
                    "' as its observer, but that particle was not returned.");
            particles = next;
            observerName = name;
            dlambda = step;
            observer = found;
            ghosts = new List<Particle>();
            prevLambdas.Clear();
            wBody = new double[3];
            X = new double[] { 1.0, 0.0, 0.0 };
            Y = new double[] { 0.0, 0.0, 1.0 };
            Z = new double[] { 0.0, 1.0, 0.0 };
            R0 = LA.Eye();
            boostStrength = 0.06;
            rotStrength = 0.001;
            HidePool();
        }

        static Particle FindByName(List<Particle> list, string name)
        {
            Particle found = null;
            for (int i = 0; i < list.Count; i++)
                if (list[i].Name == name)
                    found = list[i];
            return found;
        }

        void StepAndRender()
        {
            observer = FindByName(particles, observerName);
            if (observer == null)
                return;

            double t01 = 1.0;
            double r01 = 1.0;
            double m01 = 1.0;
            if (Input.GetKey(KeyCode.T)) t01 = SemitoneUp;
            if (Input.GetKey(KeyCode.G)) t01 = SemitoneDown;
            if (Input.GetKey(KeyCode.Y)) r01 = SemitoneUp;
            if (Input.GetKey(KeyCode.H)) r01 = SemitoneDown;
            if (Input.GetKey(KeyCode.U)) m01 = SemitoneUp;
            if (Input.GetKey(KeyCode.J)) m01 = SemitoneDown;
            boostStrength *= r01 / t01;
            dlambda *= t01;
            observer.Mass *= m01;

            var wWorld = new double[]
            {
                X[0] * wBody[0] + Y[0] * wBody[1] + Z[0] * wBody[2],
                X[1] * wBody[0] + Y[1] * wBody[1] + Z[1] * wBody[2],
                X[2] * wBody[0] + Y[2] * wBody[1] + Z[2] * wBody[2]
            };
            var R = Lorentz.TransformMatrix(
                0.0, 0.0, 0.0,
                wWorld[0] * dlambda, wWorld[1] * dlambda, wWorld[2] * dlambda);
            R0 = LA.Mul(R0, R);
            var R3 = LA.Inv3(LA.SpatialBlock(R));

            var boostInput = new double[3];
            var rotInput = new double[3];
            if (Input.GetKey(KeyCode.W)) boostInput[1] += 1.0;
            if (Input.GetKey(KeyCode.S)) boostInput[1] -= 1.0;
            if (Input.GetKey(KeyCode.A)) boostInput[0] -= 1.0;
            if (Input.GetKey(KeyCode.D)) boostInput[0] += 1.0;
            if (Input.GetKey(KeyCode.Space)) boostInput[2] += 1.0;
            if (Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift))
                boostInput[2] -= 1.0;
            if (Input.GetKey(KeyCode.UpArrow)) rotInput[0] += 1.0;
            if (Input.GetKey(KeyCode.DownArrow)) rotInput[0] -= 1.0;
            if (Input.GetKey(KeyCode.LeftArrow)) rotInput[2] += 1.0;
            if (Input.GetKey(KeyCode.RightArrow)) rotInput[2] -= 1.0;
            if (Input.GetKey(KeyCode.Q)) rotInput[1] += 1.0;
            if (Input.GetKey(KeyCode.E)) rotInput[1] -= 1.0;

            double boostNorm = LA.Norm(boostInput);
            if (boostNorm > 1e-6)
            {
                var bodyDir = new double[]
                {
                    boostInput[0] / boostNorm,
                    boostInput[1] / boostNorm,
                    boostInput[2] / boostNorm
                };
                var worldDir = new double[]
                {
                    bodyDir[0] * X[0] + bodyDir[1] * Y[0] + bodyDir[2] * Z[0],
                    bodyDir[0] * X[1] + bodyDir[1] * Y[1] + bodyDir[2] * Z[1],
                    bodyDir[0] * X[2] + bodyDir[1] * Y[2] + bodyDir[2] * Z[2]
                };
                var boostVel3 = new double[]
                {
                    worldDir[0] * boostStrength,
                    worldDir[1] * boostStrength,
                    worldDir[2] * boostStrength
                };
                if (Flags.Relativity)
                {
                    var boost = Lorentz.BoostFrom3Vel(boostVel3);
                    observer.Vel = LA.Mul(boost, observer.Vel);
                    observer.Spin = LA.Mul(boost, observer.Spin);
                }
                else
                {
                    observer.Vel[1] += boostVel3[0];
                    observer.Vel[2] += boostVel3[1];
                    observer.Vel[3] += boostVel3[2];
                }
            }

            double rotNorm = LA.Norm(rotInput);
            if (rotNorm > 1e-6)
            {
                wBody[0] += rotInput[0] / rotNorm * rotStrength / dlambda;
                wBody[1] += rotInput[1] / rotNorm * rotStrength / dlambda;
                wBody[2] += rotInput[2] / rotNorm * rotStrength / dlambda;
            }

            X = LA.Mul3(R3, X);
            Y = LA.Mul3(R3, Y);
            Z = LA.Mul3(R3, Z);
            // Spin is the angular-velocity vector from BEFORE this frame's w_body update.
            observer.Spin = new double[] { 0.0, wWorld[0], wWorld[1], wWorld[2] };
            if (Flags.Relativity)
            {
                observer.Vel = Lorentz.Normalize4Velocity(observer.Vel);
                observer.Spin = Lorentz.InitializeSpinVector(observer.Spin, observer.Vel);
            }
            else
                observer.Vel[0] = 1.0;

            double tObs;
            var view = Engine.RunNBodyStep(particles, ghosts, ref observerName, dlambda, out tObs);
            if (Flags.Relativity && Flags.Gravity)
            {
                Engine.ApplyMergers(ref particles, ref ghosts);
                observer = Engine.RebindObserver(observer, particles);
                ghosts = Engine.PruneGhosts(ghosts, observer);
            }
            observerName = observer.Name;
            if (Flags.Relativity)
                Engine.RebaseCaches(particles, ghosts, observerName);
            else
                Engine.RebaseNewtonianObserver(particles, observerName);

            RenderView(view);
        }

        void RenderView(List<ViewEvent> view)
        {
            var seen = new HashSet<string>();
            for (int i = 0; i < view.Count; i++)
            {
                var ev = view[i];
                double lam = ev.LambdaSrcRet;
                double delta;
                double previous;
                if (prevLambdas.TryGetValue(ev.Name, out previous))
                    delta = lam - previous;
                else
                    delta = 0.0;
                prevLambdas[ev.Name] = lam;
                if (delta < 1e-8)
                    delta = 1e-8;
                double brightness = Math.Min(1.0, delta * 0.5 / dlambda);
                var x4 = LA.Mul(R0, ev.X4Obs);
                var go = SphereAt(i);
                go.name = ev.Name;
                go.transform.localPosition = new Vector3((float)x4[1], (float)x4[2], (float)x4[3]);
                go.transform.localRotation = Quaternion.identity;
                double radius = sphereMeshRadius > 0.0 ? sphereMeshRadius : 0.5;
                float scale = (float)(ev.SrcMass / radius);
                go.transform.localScale = new Vector3(scale, scale, scale);
                Tint(go, (float)brightness);
                seen.Add(ev.Name);
            }
            for (int i = view.Count; i < pool.Count; i++)
            {
                if (pool[i] != null && pool[i].activeSelf)
                    pool[i].SetActive(false);
            }
            var drop = new List<string>();
            foreach (var kv in prevLambdas)
                if (!seen.Contains(kv.Key))
                    drop.Add(kv.Key);
            for (int i = 0; i < drop.Count; i++)
                prevLambdas.Remove(drop[i]);
        }

        GameObject SphereAt(int index)
        {
            while (pool.Count <= index)
                pool.Add(CreateSphere());
            var go = pool[index];
            if (go == null)
            {
                go = CreateSphere();
                pool[index] = go;
            }
            if (!go.activeSelf)
                go.SetActive(true);
            return go;
        }

        GameObject CreateSphere()
        {
            GameObject go;
            if (spherePrefab != null)
                go = Instantiate(spherePrefab, transform, false);
            else
            {
                go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                go.transform.SetParent(transform, false);
                var rend = go.GetComponent<Renderer>();
                if (rend != null)
                    rend.sharedMaterial = ViewMaterial();
            }
            var renderers = go.GetComponentsInChildren<Renderer>(true);
            for (int i = 0; i < renderers.Length; i++)
            {
                renderers[i].shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                renderers[i].receiveShadows = false;
            }
            var cols = go.GetComponentsInChildren<Collider>(true);
            for (int i = 0; i < cols.Length; i++)
                Destroy(cols[i]);
            var bodies = go.GetComponentsInChildren<Rigidbody>(true);
            for (int i = 0; i < bodies.Length; i++)
                Destroy(bodies[i]);
            return go;
        }

        Material ViewMaterial()
        {
            if (viewMaterial != null)
                return viewMaterial;
            var shader = FindViewShader();
            viewMaterial = new Material(shader);
            viewMaterial.name = "BlackHoleOrbiterView";
            SetIfPresent(viewMaterial, "_Color", Color.white);
            SetIfPresent(viewMaterial, "_BaseColor", Color.white);
            SetIfPresent(viewMaterial, "_UnlitColor", Color.white);
            return viewMaterial;
        }

        static Shader FindViewShader()
        {
            string[] names = new string[]
            {
                "Unlit/Color",
                "Universal Render Pipeline/Unlit",
                "HDRP/Unlit",
                "Sprites/Default",
                "Universal Render Pipeline/Lit",
                "HDRP/Lit",
                "Standard",
                "Diffuse"
            };
            for (int i = 0; i < names.Length; i++)
            {
                var s = Shader.Find(names[i]);
                if (s != null)
                    return s;
            }
            return Shader.Find("Hidden/InternalErrorShader");
        }

        static void SetIfPresent(Material mat, string prop, Color c)
        {
            if (mat.HasProperty(prop))
                mat.SetColor(prop, c);
        }

        void Tint(GameObject go, float brightness)
        {
            var c = new Color(brightness, brightness, brightness, 1f);
            if (colorBlock == null)
                colorBlock = new MaterialPropertyBlock();
            var renderers = go.GetComponentsInChildren<Renderer>(true);
            for (int i = 0; i < renderers.Length; i++)
            {
                renderers[i].GetPropertyBlock(colorBlock);
                colorBlock.SetColor("_Color", c);
                colorBlock.SetColor("_BaseColor", c);
                colorBlock.SetColor("_UnlitColor", c);
                colorBlock.SetColor("_EmissionColor", c);
                renderers[i].SetPropertyBlock(colorBlock);
            }
        }

        void HidePool()
        {
            for (int i = 0; i < pool.Count; i++)
                if (pool[i] != null)
                    pool[i].SetActive(false);
        }

        void HandleMenuKeys()
        {
            if (Input.GetKeyDown(KeyCode.Escape))
            {
                menuActive = false;
                return;
            }
            if (Input.GetKeyDown(KeyCode.Backspace))
            {
                if (menuText.Length > 0)
                    menuText = menuText.Substring(0, menuText.Length - 1);
                return;
            }
            if (Input.GetKeyDown(KeyCode.Return) || Input.GetKeyDown(KeyCode.KeypadEnter))
            {
                if (menuText.Length == 0)
                {
                    menuMessage = "Enter a scene number first.";
                    return;
                }
                int number;
                try
                {
                    number = int.Parse(menuText);
                    LoadScene(number);
                    menuActive = false;
                }
                catch (Exception ex)
                {
                    menuMessage = ex.Message;
                }
                return;
            }
            for (int d = 0; d <= 9; d++)
            {
                if (Input.GetKeyDown((KeyCode)((int)KeyCode.Alpha0 + d))
                    || Input.GetKeyDown((KeyCode)((int)KeyCode.Keypad0 + d)))
                {
                    menuText += d.ToString();
                    menuMessage = "Type a scene number, then press Enter.";
                    return;
                }
            }
        }

        void OnGUI()
        {
            if (!menuActive)
                return;
            var dim = new Color(0f, 0f, 0f, 0.66f);
            var prev = GUI.color;
            GUI.color = dim;
            GUI.DrawTexture(new Rect(0, 0, Screen.width, Screen.height), Texture2D.whiteTexture);
            GUI.color = prev;
            float w = 460f;
            float h = 200f;
            var panel = new Rect((Screen.width - w) * 0.5f, (Screen.height - h) * 0.5f, w, h);
            GUI.Box(panel, "Load scene");
            var label = new GUIStyle(GUI.skin.label);
            label.fontSize = 16;
            GUI.Label(new Rect(panel.x + 24, panel.y + 40, w - 48, 24), "Scene number: " + menuText + "_", label);
            GUI.Label(new Rect(panel.x + 24, panel.y + 72, w - 48, 48), menuMessage, label);
            GUI.Label(new Rect(panel.x + 24, panel.y + 124, w - 48, 24),
                "Enter: load    Esc: cancel    Backspace: erase", label);
            GUI.Label(new Rect(panel.x + 24, panel.y + 152, w - 48, 36),
                "1 orbits   2 black hole   3 cube   4 domain   5 cloud", label);
        }
    }
}

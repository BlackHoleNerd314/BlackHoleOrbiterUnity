using System;
using System.Collections.Generic;
using System.Reflection;
using UnityEngine;

namespace BlackHoleOrbiter
{
    /// <summary>
    /// GR view over the SR spheres. HDRP never calls OnRenderImage and often
    /// skips a hand-written ForwardOnly mesh shader, so the raytrace is blitted
    /// into a texture and shown by an HDRP FullScreenCustomPass when that type
    /// exists, with an HDRP/Unlit quad as the fallback.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    [DefaultExecutionOrder(100)]
    [AddComponentMenu("Black Hole Orbiter/GR Raytrace")]
    public class GRRaytraceRenderer : MonoBehaviour
    {
        const int MaxSrc = 4;
        const int Samples = 64;

        [Tooltip("Off: the camera shows only the existing SR spheres.")]
        public bool grImage = true;

        [Range(0.25f, 1f)]
        public float resolutionScale = 0.5f;

        [Tooltip("Euler steps per ray. The sandwich is the engine's, so this is the only quality knob.")]
        [Range(16, 96)]
        public int maxSteps = 64;

        [Tooltip("0 white horizon, 1 photon tint, 2 step count.")]
        [Range(0, 2)]
        public int mode = 1;

        [Tooltip("How often a source is plunged to a converged surface. 0 disables the finder. One source is refined per call so a merger does not stall the frame.")]
        public int finderEvery = 8;

        public int finderRays = 3;
        public int finderSteps = 16;

        Camera cam;
        Material mat;
        Material present;
        Texture2D bank;
        RenderTexture trace;
        GameObject quad;
        Component customVolume;
        object customPass;
        float[] bankData;
        FieldInfo fParticles;
        FieldInfo fGhosts;
        FieldInfo fObserver;
        FieldInfo fR0;
        bool fieldsReady;
        bool loggedBind;
        int frame;
        int lastSourceCount;
        string signature = "";
        string status = "GR: starting";
        readonly float[] surface = new float[MaxSrc];
        readonly List<Particle> upload = new List<Particle>(MaxSrc);

        void Awake()
        {
            cam = GetComponent<Camera>();
            for (int i = 0; i < MaxSrc; i++)
                surface[i] = -1f;
        }

        void OnDisable()
        {
            if (quad != null)
                Destroy(quad);
            if (customVolume != null)
                Destroy(customVolume);
            if (mat != null)
                Destroy(mat);
            if (present != null)
                Destroy(present);
            if (bank != null)
                Destroy(bank);
            if (trace != null)
                trace.Release();
            quad = null;
            customVolume = null;
            customPass = null;
            mat = null;
            present = null;
            bank = null;
            trace = null;
        }

        void LateUpdate()
        {
            if (Input.GetKeyDown(KeyCode.F2))
                grImage = !grImage;
            if (Input.GetKeyDown(KeyCode.F3))
                mode = (mode + 1) % 3;
            if (!grImage)
            {
                status = "GR: hidden (F2)";
                SetOverlay(false);
                return;
            }
            EnsureMaterial();
            EnsureOverlay();
            if (mat == null || present == null)
            {
                status = "GR: present shader missing";
                return;
            }
            Upload();
            BlitRaytrace();
            FitQuad();
            SetOverlay(true);
        }

        void OnGUI()
        {
            if (!grImage)
                return;
            var style = new GUIStyle(GUI.skin.box);
            style.fontSize = 14;
            style.alignment = TextAnchor.UpperLeft;
            style.normal.textColor = Color.white;
            GUI.Box(new Rect(8, 8, 520, 28), status, style);
        }

        void SetOverlay(bool on)
        {
            if (quad != null)
                quad.SetActive(on);
            if (customVolume is Behaviour behaviour)
                behaviour.enabled = on;
        }

        void EnsureOverlay()
        {
            if (present != null)
                return;
            var shader = Shader.Find("BlackHoleOrbiter/GRFullscreen");
            bool fullscreen = shader != null;
            if (!fullscreen)
                shader = Shader.Find("HDRP/Unlit");
            if (shader == null)
                shader = Shader.Find("BlackHoleOrbiter/GRPresent");
            if (shader == null)
            {
                Debug.LogError("Black Hole Sky: no present shader. Import GRFullscreen, or use HDRP/Unlit.");
                status = "GR: no present shader";
                return;
            }
            present = new Material(shader);
            present.name = "BlackHoleSky-GRPresent";
            present.SetColor("_UnlitColor", Color.white);
            present.SetColor("_BaseColor", Color.white);
            present.EnableKeyword("_UNLITCOLORMAP");
            present.renderQueue = 4000;
            if (fullscreen)
                TryCustomPass();
            EnsureQuad();
            Debug.Log("Black Hole Sky: present shader " + shader.name
                + (customPass != null ? ", HDRP custom pass on." : ", quad fallback."));
        }

        void TryCustomPass()
        {
            var volumeType = Type.GetType("UnityEngine.Rendering.HighDefinition.CustomPassVolume, Unity.RenderPipelines.HighDefinition.Runtime");
            var passType = Type.GetType("UnityEngine.Rendering.HighDefinition.FullScreenCustomPass, Unity.RenderPipelines.HighDefinition.Runtime");
            if (volumeType == null || passType == null)
            {
                status = "GR: HDRP custom pass type not found, using quad";
                return;
            }
            customVolume = gameObject.GetComponent(volumeType);
            if (customVolume == null)
                customVolume = gameObject.AddComponent(volumeType);
            volumeType.GetProperty("isGlobal")?.SetValue(customVolume, false);
            volumeType.GetProperty("targetCamera")?.SetValue(customVolume, cam);
            var injProp = volumeType.GetProperty("injectionPoint");
            if (injProp != null)
            {
                try { injProp.SetValue(customVolume, Enum.Parse(injProp.PropertyType, "AfterPostProcess")); }
                catch { }
            }
            MethodInfo add = null;
            foreach (var m in volumeType.GetMethods())
            {
                if (m.Name == "AddPassOfType" && m.IsGenericMethodDefinition)
                {
                    add = m;
                    break;
                }
            }
            if (add == null)
            {
                status = "GR: custom pass volume has no AddPassOfType";
                return;
            }
            customPass = add.MakeGenericMethod(passType).Invoke(customVolume, null);
            passType.GetField("fullscreenPassMaterial")?.SetValue(customPass, present);
            var target = passType.GetField("targetColorBuffer");
            if (target != null)
            {
                try { target.SetValue(customPass, Enum.Parse(target.FieldType, "Camera")); }
                catch { }
            }
            passType.GetField("fetchColorBuffer")?.SetValue(customPass, false);
            status = "GR: HDRP custom pass";
        }

        void EnsureQuad()
        {
            if (quad != null)
                return;
            quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
            quad.name = "GR Blit Quad";
            quad.layer = gameObject.layer;
            quad.transform.SetParent(transform, false);
            var col = quad.GetComponent<Collider>();
            if (col != null)
                Destroy(col);
            var rend = quad.GetComponent<MeshRenderer>();
            rend.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            rend.receiveShadows = false;
            rend.lightProbeUsage = UnityEngine.Rendering.LightProbeUsage.Off;
            rend.reflectionProbeUsage = UnityEngine.Rendering.ReflectionProbeUsage.Off;
            var quadShader = Shader.Find("HDRP/Unlit");
            if (quadShader == null)
                quadShader = Shader.Find("BlackHoleOrbiter/GRPresent");
            if (quadShader == null)
            {
                Destroy(quad);
                quad = null;
                return;
            }
            var quadMat = new Material(quadShader);
            quadMat.SetColor("_UnlitColor", Color.white);
            quadMat.EnableKeyword("_UNLITCOLORMAP");
            quadMat.renderQueue = 4000;
            rend.sharedMaterial = quadMat;
            if (customPass == null)
                present = quadMat;
            else
                present = present ?? quadMat;
        }

        void FitQuad()
        {
            if (quad == null)
                return;
            float d = Mathf.Max(cam.nearClipPlane * 4f, 0.05f);
            float half = Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
            float h = 2f * d * half;
            float w = h * Mathf.Max(cam.aspect, 0.01f);
            quad.transform.localPosition = new Vector3(0f, 0f, d);
            quad.transform.localRotation = Quaternion.identity;
            quad.transform.localScale = new Vector3(w, h, 1f);
        }

        void BlitRaytrace()
        {
            int w = Mathf.Max(32, Mathf.RoundToInt(cam.pixelWidth * resolutionScale));
            int h = Mathf.Max(32, Mathf.RoundToInt(cam.pixelHeight * resolutionScale));
            if (trace == null || trace.width != w || trace.height != h)
            {
                if (trace != null)
                    trace.Release();
                trace = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32);
                trace.name = "GR Raytrace";
                trace.filterMode = FilterMode.Bilinear;
                trace.Create();
            }
            mat.SetVector("_Res", new Vector4(w, h, 0, 0));
            mat.SetFloat("_Fov", cam.fieldOfView * Mathf.Deg2Rad);
            Graphics.Blit(Texture2D.blackTexture, trace, mat, 0);
            Assign(present, trace);
            if (quad != null)
            {
                var rend = quad.GetComponent<MeshRenderer>();
                if (rend != null)
                    Assign(rend.sharedMaterial, trace);
            }
        }

        static void Assign(Material m, Texture tex)
        {
            if (m == null)
                return;
            m.mainTexture = tex;
            m.SetTexture("_MainTex", tex);
            m.SetTexture("_UnlitColorMap", tex);
            m.SetTexture("_BaseColorMap", tex);
            m.SetTexture("_EmissiveColorMap", tex);
        }

        void EnsureMaterial()
        {
            if (mat != null)
                return;
            var shader = Shader.Find("BlackHoleOrbiter/GRGeodesic");
            if (shader == null)
            {
                Debug.LogError("Black Hole Sky: shader BlackHoleOrbiter/GRGeodesic was not imported.");
                grImage = false;
                status = "GR: GRGeodesic missing";
                return;
            }
            mat = new Material(shader);
            mat.name = "BlackHoleSky-GR";
            bank = new Texture2D(Samples, MaxSrc * 3, TextureFormat.RGBAFloat, false, true);
            bank.filterMode = FilterMode.Point;
            bank.wrapMode = TextureWrapMode.Clamp;
            bankData = new float[Samples * MaxSrc * 3 * 4];
        }

        void Upload()
        {
            if (mat == null)
                return;
            BindFields();
            var driver = GetComponent<BlackHoleOrbiterDriver>();
            if (driver == null || !fieldsReady)
            {
                mat.SetFloat("_S", 0);
                status = driver == null ? "GR: no orbiter driver on this camera" : "GR: could not bind driver fields";
                return;
            }
            var particles = fParticles.GetValue(driver) as List<Particle>;
            var ghosts = fGhosts != null ? fGhosts.GetValue(driver) as List<Particle> : null;
            var observer = fObserver != null ? fObserver.GetValue(driver) as Particle : null;
            var R0 = fR0 != null ? fR0.GetValue(driver) as double[,] : null;

            upload.Clear();
            Consider(particles, observer);
            Consider(ghosts, observer);
            upload.Sort(CompareSources);
            if (upload.Count > MaxSrc)
                upload.RemoveRange(MaxSrc, upload.Count - MaxSrc);
            lastSourceCount = upload.Count;

            string sig = Signature(upload);
            bool changed = sig != signature;
            signature = sig;
            frame++;
            bool runFinder = finderEvery > 0 && (changed || (frame % finderEvery) == 0);
            if (changed)
            {
                for (int i = 0; i < MaxSrc; i++)
                    surface[i] = -1f;
            }

            double tFloor = 0.0;
            bool any = false;
            int finderSlot = -1;
            if (runFinder && upload.Count > 0)
                finderSlot = (frame / Math.Max(finderEvery, 1)) % upload.Count;

            for (int s = 0; s < MaxSrc; s++)
            {
                if (s >= upload.Count)
                {
                    SetSource(s, 0, -1, new Vector4(0, 1, 0, 0), new Vector4(-1e20f, 1e20f, 0, 0));
                    continue;
                }
                var p = upload[s];
                double t0 = p.CacheTMin;
                double t1 = p.CacheTMax;
                if (!any || t0 < tFloor)
                    tFloor = t0;
                any = true;
                float birth = p.BirthTime.HasValue ? (float)p.BirthTime.Value : -1e20f;
                float death = p.DeathTime.HasValue ? (float)p.DeathTime.Value : 1e20f;
                SetSource(s, (float)p.Mass, surface[s], new Vector4((float)t0, (float)t1, 0, 0), new Vector4(birth, death, 0, 0));
                for (int j = 0; j < Samples; j++)
                {
                    double t = Samples == 1 ? t0 : t0 + (t1 - t0) * j / (Samples - 1.0);
                    double[] pos, vel, spin;
                    double lam;
                    p.InterpolateAt(t, out pos, out vel, out spin, out lam);
                    if (R0 != null)
                    {
                        pos = LA.Mul(R0, pos);
                        vel = LA.Mul(R0, vel);
                        spin = LA.Mul(R0, spin);
                    }
                    WriteTexel(s, j, 0, pos);
                    WriteTexel(s, j, 1, vel);
                    WriteTexel(s, j, 2, spin);
                }
                if (runFinder && s == finderSlot)
                {
                    var origin = observer != null
                        ? (double[])observer.Pos.Clone()
                        : new double[] { 0, 0, 0, 0 };
                    double r = GRSandwich.FindSurfaceRadius(p, upload, origin, finderRays, finderSteps);
                    if (r > 0.0)
                        surface[s] = (float)r;
                    SetSource(s, (float)p.Mass, surface[s], new Vector4((float)t0, (float)t1, 0, 0), new Vector4(birth, death, 0, 0));
                }
            }

            bank.SetPixelData(bankData, 0);
            bank.Apply(false, false);
            mat.SetTexture("_Bank", bank);
            mat.SetFloat("_NT", Samples);
            mat.SetFloat("_S", upload.Count);
            mat.SetFloat("_MaxSteps", maxSteps);
            mat.SetFloat("_HFrac", 0.22f);
            mat.SetFloat("_HMin", 1e-3f);
            mat.SetFloat("_HMax", 1e5f);
            mat.SetFloat("_TFloor", any ? (float)tFloor : 0f);
            mat.SetFloat("_Mode", mode);
            status = "GR: " + upload.Count + " sources"
                + (customPass != null ? ", custom pass" : ", quad")
                + (upload.Count == 0 ? " — red means the driver fields were empty" : " — dark blue is a miss, bright is a horizon");
        }

        void SetSource(int s, float mass, float rSurf, Vector4 win, Vector4 life)
        {
            mat.SetFloat("_Mass" + s, mass);
            mat.SetFloat("_RSurf" + s, rSurf);
            mat.SetVector("_Win" + s, win);
            mat.SetVector("_Life" + s, life);
        }

        void WriteTexel(int s, int j, int field, double[] v4)
        {
            int y = s * 3 + field;
            int i = ((y * Samples) + j) * 4;
            bankData[i] = (float)v4[0];
            bankData[i + 1] = (float)v4[1];
            bankData[i + 2] = (float)v4[2];
            bankData[i + 3] = (float)v4[3];
        }

        void Consider(List<Particle> list, Particle observer)
        {
            if (list == null)
                return;
            for (int i = 0; i < list.Count; i++)
            {
                var p = list[i];
                if (p == null || p == observer || p.Mass <= 0.0)
                    continue;
                if (p.Cache == null || p.Cache.N <= 0)
                    continue;
                upload.Add(p);
            }
        }

        static int CompareSources(Particle a, Particle b)
        {
            int ghost = a.IsGhost.CompareTo(b.IsGhost);
            if (ghost != 0)
                return ghost;
            return b.Mass.CompareTo(a.Mass);
        }

        static string Signature(List<Particle> list)
        {
            var s = "";
            for (int i = 0; i < list.Count; i++)
                s += list[i].Name + ":" + list[i].IsGhost + "|";
            return s;
        }

        void BindFields()
        {
            if (fieldsReady)
                return;
            const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            var t = typeof(BlackHoleOrbiterDriver);
            fParticles = FindField(t, flags, "particles", "Particles");
            fGhosts = FindField(t, flags, "ghosts", "Ghosts");
            fObserver = FindField(t, flags, "observer", "Observer");
            fR0 = FindField(t, flags, "R0", "r0");
            fieldsReady = fParticles != null;
            if (!fieldsReady && !loggedBind)
            {
                loggedBind = true;
                Debug.LogError("Black Hole Sky: could not read particles on BlackHoleOrbiterDriver. Public and private names were both tried.");
            }
        }

        static FieldInfo FindField(Type t, BindingFlags flags, params string[] names)
        {
            for (int i = 0; i < names.Length; i++)
            {
                var f = t.GetField(names[i], flags);
                if (f != null)
                    return f;
            }
            return null;
        }
    }
}

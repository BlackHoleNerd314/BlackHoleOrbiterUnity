#if UNITY_EDITOR
using UnityEditor;
using UnityEngine;

namespace BlackHoleOrbiter
{
    public static class BlackHoleOrbiterSetup
    {
        [MenuItem("Black Hole Orbiter/Create Viewer Camera")]
        public static void CreateViewerCamera()
        {
            var go = new GameObject("Black Hole Orbiter");
            go.tag = "MainCamera";
            var cam = go.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Color.black;
            go.AddComponent<AudioListener>();
            go.AddComponent<BlackHoleOrbiterDriver>();
            go.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            Selection.activeGameObject = go;
        }
    }
}
#endif

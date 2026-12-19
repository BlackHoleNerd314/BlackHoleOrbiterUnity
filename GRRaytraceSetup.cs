#if UNITY_EDITOR
using UnityEditor;
using UnityEngine;

namespace BlackHoleOrbiter
{
    public static class GRRaytraceSetup
    {
        [MenuItem("Black Hole Orbiter/Add GR Raytrace To Selected Camera")]
        public static void AddToSelected()
        {
            var go = Selection.activeGameObject;
            if (go == null || go.GetComponent<Camera>() == null)
            {
                EditorUtility.DisplayDialog(
                    "Black Hole Sky",
                    "Select the camera that already has Black Hole Orbiter Driver.",
                    "OK");
                return;
            }
            if (go.GetComponent<GRRaytraceRenderer>() == null)
                go.AddComponent<GRRaytraceRenderer>();
        }
    }
}
#endif

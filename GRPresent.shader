// Mesh fallback. HDRP draws HDRP/Unlit (set from the renderer). This file
// is only used if that shader is missing. It does not include Core
// SpaceTransforms: those need UNITY_MATRIX_M, which a bare pass does not
// define, and that was the compile error.
Shader "BlackHoleOrbiter/GRPresent"
{
    Properties
    {
        [MainTexture] _MainTex ("Raytrace", 2D) = "black" {}
        [MainColor] _UnlitColor ("Color", Color) = (1, 1, 1, 1)
    }
    SubShader
    {
        Tags { "Queue" = "Overlay" "RenderType" = "Opaque" "IgnoreProjector" = "True" }
        Pass
        {
            ZTest Always
            ZWrite Off
            Cull Off
            Lighting Off
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            sampler2D _MainTex;
            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
            v2f vert(appdata_img v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord;
                return o;
            }
            fixed4 frag(v2f i) : SV_Target { return tex2D(_MainTex, i.uv); }
            ENDCG
        }
    }
    Fallback Off
}

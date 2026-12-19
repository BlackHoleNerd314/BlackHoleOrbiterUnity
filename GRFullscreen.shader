// HDRP fullscreen present. Drawn by a CustomPassVolume the renderer
// creates at play time. HDRP does not call OnRenderImage, and a mesh
// with a hand-written ForwardOnly pass is often skipped.
Shader "BlackHoleOrbiter/GRFullscreen"
{
    Properties
    {
        _MainTex ("Raytrace", 2D) = "black" {}
    }
    HLSLINCLUDE
    #pragma vertex Vert
    #pragma fragment Frag
    #include "Packages/com.unity.render-pipelines.high-definition/Runtime/RenderPipeline/RenderPass/CustomPass/CustomPassCommon.hlsl"

    TEXTURE2D(_MainTex);
    SAMPLER(sampler_MainTex);

    float4 Frag(Varyings varyings) : SV_Target
    {
        UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(varyings);
        float2 uv = varyings.positionCS.xy * _ScreenSize.zw;
        return SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, uv);
    }
    ENDHLSL
    SubShader
    {
        Tags { "RenderPipeline" = "HDRenderPipeline" }
        Pass
        {
            Name "Custom Pass"
            ZWrite Off
            ZTest Always
            Blend Off
            Cull Off
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            ENDHLSL
        }
    }
    Fallback Off
}

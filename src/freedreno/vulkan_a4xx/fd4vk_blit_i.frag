#version 450
/* Blits: sample the source at the fragment's position mapped into the
 * source rectangle (normalized coordinates) */
layout(set = 0, binding = 0) uniform isampler2D t;
layout(push_constant) uniform P { vec4 rect; float depth; float pad[3]; vec4 map; };
layout(location = 0) out ivec4 o;

void main()
{
	vec2 uv = gl_FragCoord.xy * map.xy + map.zw;
	o = textureLod(t, uv, 0.0);
}

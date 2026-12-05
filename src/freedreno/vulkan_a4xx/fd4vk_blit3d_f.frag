#version 450
/* Blits from 3D images: as fd4vk_blit_f, with the source slice coordinate
 * between slices so linear filtering blends the two nearest ones */
layout(set = 0, binding = 0) uniform sampler3D t;
layout(push_constant) uniform P { vec4 rect; float depth; float w; float pad[2]; vec4 map; };
layout(location = 0) out vec4 o;

void main()
{
	vec2 uv = gl_FragCoord.xy * map.xy + map.zw;
	o = textureLod(t, vec3(uv, w), 0.0);
}

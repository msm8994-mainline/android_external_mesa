#version 450
/* Resolves the copy engine cannot do: the 4 samples of a multisampled
 * image (4x wide view) averaged, or sample 0 for integer formats */
layout(set = 0, binding = 0) uniform isampler2D t;
layout(push_constant) uniform P { vec4 rect; float depth; int dx; int dy; };
layout(location = 0) out ivec4 o;

void main()
{
	ivec2 p = ivec2(gl_FragCoord.xy) + ivec2(dx, dy);
	int x = p.x * 4;
	o = texelFetch(t, ivec2(x, p.y), 0);
}

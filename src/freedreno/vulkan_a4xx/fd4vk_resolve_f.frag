#version 450
/* Resolves the copy engine cannot do: the 4 samples of a multisampled
 * image (4x wide view) averaged, or sample 0 for integer formats */
layout(set = 0, binding = 0) uniform sampler2D t;
layout(push_constant) uniform P { vec4 rect; float depth; int dx; int dy; int sample0; };
layout(location = 0) out vec4 o;

void main()
{
	ivec2 p = ivec2(gl_FragCoord.xy) + ivec2(dx, dy);
	int x = p.x * 4;
	if (sample0 != 0) {
		o = texelFetch(t, ivec2(x, p.y), 0);
		return;
	}
	o = (texelFetch(t, ivec2(x, p.y), 0) + texelFetch(t, ivec2(x + 1, p.y), 0) + texelFetch(t, ivec2(x + 2, p.y), 0) + texelFetch(t, ivec2(x + 3, p.y), 0)) * 0.25;
}

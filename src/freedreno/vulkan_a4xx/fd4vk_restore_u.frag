#version 450
/* GMEM loads: copy texels at the fragment position into the attachment */
layout(set = 0, binding = 0) uniform usampler2D t;
layout(location = 0) out uvec4 o;

void main()
{
	o = texelFetch(t, ivec2(gl_FragCoord.xy), 0);
}

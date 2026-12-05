#version 450
/* GMEM loads: copy texels at the fragment position into the attachment.
 * Multisampled attachments: one draw per sample (sample mask), texel
 * x * scale + sample of the 4x wide view. */
layout(set = 0, binding = 0) uniform isampler2D t;
layout(push_constant) uniform P { vec4 rect; float depth; int scale; int smp; };
layout(location = 0) out ivec4 o;

void main()
{
	ivec2 p = ivec2(gl_FragCoord.xy);
	o = texelFetch(t, ivec2(p.x * scale + smp, p.y), 0);
}

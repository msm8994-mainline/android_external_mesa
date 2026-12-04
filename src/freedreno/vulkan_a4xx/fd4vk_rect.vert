#version 450
/* Internal draws: a rect list of two corners in NDC, at one depth */
layout(push_constant) uniform P { vec4 rect; float depth; };

void main()
{
	gl_Position = vec4(gl_VertexIndex == 0 ? rect.xy : rect.zw, depth, 1.0);
}

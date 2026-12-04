#version 450
/* Internal clears: raw clear values for up to 8 attachments */
layout(push_constant) uniform P { vec4 rect; float depth; float pad[3]; uvec4 color[8]; };
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;

void main()
{
	o0 = uintBitsToFloat(color[0]);
	o1 = uintBitsToFloat(color[1]);
	o2 = uintBitsToFloat(color[2]);
	o3 = uintBitsToFloat(color[3]);
	o4 = uintBitsToFloat(color[4]);
	o5 = uintBitsToFloat(color[5]);
	o6 = uintBitsToFloat(color[6]);
	o7 = uintBitsToFloat(color[7]);
}

#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require

#include "shader_common.h"

// payload
layout(location = 0) rayPayloadInEXT PassableInfo pld;

void main()
{
	const float ray_dir_y = gl_WorldRayDirectionEXT.y;

	if (ray_dir_y > 0.0)
		pld.color = mix(vec3(1.0f), vec3(0.25f, 0.5f, 1.0f), ray_dir_y);
	else
		pld.color = vec3(0.03);

	pld.rayHitSky = true;
}
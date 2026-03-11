#version 460
#extension GL_GOOGLE_include_directive : require
#include "closest_hit_common.h"

void main()
{
	HitInfo hit_info = getObjectHitInfo();

	pld.color = vec3(0.99);
	pld.rayOrigin = offsetPositionAlongNormal(hit_info.worldPosition, hit_info.worldNormal);
	pld.rayDirection = diffuseReflection(hit_info.worldNormal, pld.rngState);
	pld.rayHitSky = false;
}
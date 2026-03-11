#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_GOOGLE_include_directive : require
#include "../common.h"
#include "shader_common.h"

layout(binding = BINDING_IMAGEDATA, set = 0, rgba32f) uniform image2D storage_image;
layout(binding = BINDING_TLAS, set = 0) uniform accelerationStructureEXT tlas;

layout(push_constant) uniform PushConsts
{
	PushConstants push_constants;
};

// payloads used to send info between shaders
layout(location = 0) rayPayloadEXT PassableInfo pld;

vec2 randGaussian(inout uint rng_state)
{
	const float u1 = max(1e-38, stepAndOutputRNGFloat(rng_state));
	const float u2 = stepAndOutputRNGFloat(rng_state);
	float r = sqrt(-2.0 * log(u1));
	const float theta = 2.0 * k_pi * u2;
	return r * vec2(cos(theta), sin(theta));
}

void main()
{
	const ivec2 resolution = imageSize(storage_image);

	const ivec2 pixel = ivec2(gl_LaunchIDEXT.xy);

	if ((pixel.x >= resolution.x) || (pixel.y >= resolution.y))
	{
		return;
	}

	pld.rngState = uint((push_constants.sample_batch * resolution.y + pixel.y) * resolution.x + pixel.x);

	// scene uses right-handed coordinate system w/ y axis up
	const vec3 camera_origin = vec3(-0.001, 0.0, 53.0);

	const float fov_vertical_slope = 1.0 / 5.0;

	vec3 summed_pixel_color = vec3(0.0);

	const int NUM_SAMPLES = 32;
	for (int sample_index = 0; sample_index < NUM_SAMPLES; ++sample_index)
	{
		vec3 ray_origin = camera_origin;

		const vec2 rand_pixel_center = vec2(pixel) + vec2(0.5) + 0.375 * randGaussian(pld.rngState);
		const vec2 screen_uv = vec2((2.0 * rand_pixel_center.x - resolution.x) / resolution.y, -(2.0 * rand_pixel_center.y - resolution.y) / resolution.y);

		vec3 ray_direction = vec3(fov_vertical_slope * screen_uv.x, fov_vertical_slope * screen_uv.y, -1.0);
		ray_direction = normalize(ray_direction);

		vec3 accumulated_ray_color = vec3(1.0);

		for (int traced_segments = 0; traced_segments < 32; ++traced_segments)
		{
			traceRayEXT(tlas,
						gl_RayFlagsOpaqueEXT,
						0xFF,
						0,             // sbt record offset
						0,             // sbt record stride for offset
						0,             // miss index
						ray_origin,
						0.0,           // min t
						ray_direction,
						10000.0,       // max t
						0);            // location of payload

			accumulated_ray_color *= pld.color;

			if (pld.rayHitSky)
			{
				summed_pixel_color += accumulated_ray_color;
				break;
			}
			else
			{
				ray_origin = pld.rayOrigin;
				ray_direction = pld.rayDirection;
			}
		}
	}

	vec3 avg_pixel_color = summed_pixel_color / float(NUM_SAMPLES);
	if (push_constants.sample_batch != 0)
	{
		const vec3 prev_ag_color = imageLoad(storage_image, pixel).rgb;

		avg_pixel_color = (push_constants.sample_batch * prev_ag_color + avg_pixel_color) / (push_constants.sample_batch + 1);
	}
	imageStore(storage_image, pixel, vec4(avg_pixel_color, 0.0));
}
#include <array>
#include <random>

#include <nvvk/context_vk.hpp>
#include <nvvk/error_vk.hpp>
#include <nvvk/resourceallocator_vk.hpp>
#include <nvvk/structs_vk.hpp>
#include <nvvk/shaders_vk.hpp>
#include <nvvk/descriptorsets_vk.hpp>
#include <nvvk/raytraceKHR_vk.hpp>
#include <nvvk/images_vk.hpp>

#include <glm/glm.hpp>
#include <glm/gtx/transform.hpp>

#include <nvh/fileoperations.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

#include "common.h"
PushConstants push_constants;
const uint32_t render_width = 800;
const uint32_t render_height = 600;

VkCommandBuffer allocateAndBeginOneTimeCommandBuffer(VkDevice device, VkCommandPool cmd_pool)
{
    VkCommandBufferAllocateInfo cmd_alloc_info = nvvk::make<VkCommandBufferAllocateInfo>();
    cmd_alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc_info.commandPool = cmd_pool;
    cmd_alloc_info.commandBufferCount = 1;
    VkCommandBuffer cmd_buffer;
    NVVK_CHECK(vkAllocateCommandBuffers(device, &cmd_alloc_info, &cmd_buffer));
    VkCommandBufferBeginInfo begin_info = nvvk::make<VkCommandBufferBeginInfo>();
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    NVVK_CHECK(vkBeginCommandBuffer(cmd_buffer, &begin_info));
    return cmd_buffer;
}

void endSubmitWaitFreeCommandBuffer(VkDevice device, VkQueue queue, VkCommandPool cmd_pool, VkCommandBuffer& cmd_buffer)
{
    NVVK_CHECK(vkEndCommandBuffer(cmd_buffer));
    VkSubmitInfo submit_info = nvvk::make<VkSubmitInfo>();
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd_buffer;
    NVVK_CHECK(vkQueueSubmit(queue, 1, &submit_info, VK_NULL_HANDLE));
    NVVK_CHECK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(device, cmd_pool, 1, &cmd_buffer);
}

VkDeviceAddress getBufferDeviceAddress(VkDevice device, VkBuffer buffer)
{
    VkBufferDeviceAddressInfo address_info = nvvk::make<VkBufferDeviceAddressInfo>();
    address_info.buffer = buffer;
    return vkGetBufferDeviceAddress(device, &address_info);
}

int main(int argc, const char** argv)
{
    nvvk::ContextCreateInfo device_info;
    device_info.apiMajor = 1;
    device_info.apiMinor = 2;
    device_info.addDeviceExtension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = nvvk::make<VkPhysicalDeviceAccelerationStructureFeaturesKHR>();
    device_info.addDeviceExtension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, false, &as_features);
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_pipeline_features = nvvk::make<VkPhysicalDeviceRayTracingPipelineFeaturesKHR>();
    device_info.addDeviceExtension(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, false, &rt_pipeline_features);

    nvvk::Context context;
    context.init(device_info);
    assert(as_features.accelerationStructure == VK_TRUE && rt_pipeline_features.rayTracingPipeline == VK_TRUE);

    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_pipeline_properties = nvvk::make<VkPhysicalDeviceRayTracingPipelinePropertiesKHR>();
    VkPhysicalDeviceProperties2 physical_device_properties = nvvk::make<VkPhysicalDeviceProperties2>();
    physical_device_properties.pNext = &rt_pipeline_properties;
    vkGetPhysicalDeviceProperties2(context.m_physicalDevice, &physical_device_properties);
    const VkDeviceSize sbt_header_size = rt_pipeline_properties.shaderGroupHandleSize;
    const VkDeviceSize sbt_base_alignment = rt_pipeline_properties.shaderGroupBaseAlignment;
    const VkDeviceSize sbt_handle_alignment = rt_pipeline_properties.shaderGroupHandleAlignment;

    // compute stride b/w sbt records
    assert(sbt_base_alignment % sbt_handle_alignment == 0); // contiguous in memory
    const VkDeviceSize sbt_stride = sbt_base_alignment * ((sbt_header_size + sbt_base_alignment - 1) / sbt_base_alignment);
    assert(sbt_stride <= rt_pipeline_properties.maxShaderGroupStride);

    // init debug utilities
    nvvk::DebugUtil debug_util(context);

    // create allocator
    nvvk::ResourceAllocatorDedicated allocator;
    allocator.init(context, context.m_physicalDevice);

    // create image
    VkImageCreateInfo image_create_info = nvvk::make<VkImageCreateInfo>();
    image_create_info.imageType = VK_IMAGE_TYPE_2D;
    image_create_info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    image_create_info.extent = { render_width, render_height, 1 };
    image_create_info.mipLevels = 1;
    image_create_info.arrayLayers = 1;
    image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_create_info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    nvvk::Image image = allocator.createImage(image_create_info);
    debug_util.setObjectName(image.image, "image");

    // create image view covering the entire image
    VkImageViewCreateInfo image_view_create_info = nvvk::make<VkImageViewCreateInfo>();
    image_view_create_info.image = image.image;
    image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    image_view_create_info.format = image_create_info.format;
    image_view_create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    image_view_create_info.subresourceRange.baseArrayLayer = 0;
    image_view_create_info.subresourceRange.layerCount = 1;
    image_view_create_info.subresourceRange.baseMipLevel = 0;
    image_view_create_info.subresourceRange.levelCount = 1;
    VkImageView image_view;
    NVVK_CHECK(vkCreateImageView(context, &image_view_create_info, nullptr, &image_view));
    debug_util.setObjectName(image_view, "image_view");

    // create linear image to be accessed from the CPU
    image_create_info.tiling = VK_IMAGE_TILING_LINEAR;
    image_create_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    nvvk::Image image_linear = allocator.createImage(image_create_info, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    debug_util.setObjectName(image_linear.image, "image_linear");

    const std::string exe_path(argv[0], std::string(argv[0]).find_last_of("/\\") + 1);
    std::vector<std::string> search_paths = { exe_path + PROJECT_RELDIRECTORY, exe_path + PROJECT_RELDIRECTORY "..", exe_path + PROJECT_RELDIRECTORY "../..", exe_path + PROJECT_NAME };

    // load mesh from OBJ file
    tinyobj::ObjReader reader;
    reader.ParseFromFile(nvh::findFile("scenes/CornellBox-Original-Merged.obj", search_paths));
    assert(reader.Valid());

    const std::vector<tinyobj::real_t> obj_vertices = reader.GetAttrib().GetVertices();

    const std::vector<tinyobj::shape_t> obj_shapes = reader.GetShapes();
    assert(obj_shapes.size() == 1);
    const tinyobj::shape_t& obj_shape = obj_shapes[0];
    std::vector<uint32_t> obj_indices;
    obj_indices.reserve(obj_shape.mesh.indices.size());
    for (const tinyobj::index_t& index : obj_shape.mesh.indices)
    {
        obj_indices.push_back(index.vertex_index);
    }

    // create command pool
    VkCommandPoolCreateInfo cmd_pool_info = nvvk::make<VkCommandPoolCreateInfo>();
    cmd_pool_info.queueFamilyIndex = context.m_queueGCT;
    VkCommandPool cmd_pool;
    NVVK_CHECK(vkCreateCommandPool(context, &cmd_pool_info, nullptr, &cmd_pool));
    debug_util.setObjectName(cmd_pool, "cmd_pool");

    // upload vertex and index buffers to GPU
    nvvk::Buffer vertex_buffer, index_buffer;
    {
        VkCommandBuffer upload_cmd_buffer = allocateAndBeginOneTimeCommandBuffer(context, cmd_pool);

        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        vertex_buffer = allocator.createBuffer(upload_cmd_buffer, obj_vertices, usage);
        index_buffer = allocator.createBuffer(upload_cmd_buffer, obj_indices, usage);

        // transition layout of image
        const VkAccessFlags src_accesses = 0;
        const VkAccessFlags dst_image_accesses = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        const VkAccessFlags dst_image_linear_accesses = VK_ACCESS_TRANSFER_WRITE_BIT;

        const VkPipelineStageFlags src_stages = nvvk::makeAccessMaskPipelineStageFlags(src_accesses);
        const VkPipelineStageFlags dst_stages = nvvk::makeAccessMaskPipelineStageFlags(dst_image_accesses | dst_image_linear_accesses);
        VkImageMemoryBarrier image_barriers[2];
        // for image UNDEFINED to GENERAL
        image_barriers[0] = nvvk::makeImageMemoryBarrier(image.image, src_accesses, dst_image_accesses, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
        // for image_linear UNDEFINED to TRANSFER_DST_OPTIMAL
        image_barriers[1] = nvvk::makeImageMemoryBarrier(image_linear.image, src_accesses, dst_image_linear_accesses, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);

        // imclude image barriers in pipeline barrier
        vkCmdPipelineBarrier(upload_cmd_buffer, src_stages, dst_stages, 0,
                             0, nullptr,
                             0, nullptr,
                             2, image_barriers);

        endSubmitWaitFreeCommandBuffer(context, context.m_queueGCT, cmd_pool, upload_cmd_buffer);
        allocator.finalizeAndReleaseStaging();
    }

    // describe bottom level acceleration structure
    std::vector<nvvk::RaytracingBuilderKHR::BlasInput> blases;
    {
        nvvk::RaytracingBuilderKHR::BlasInput blas;

        VkDeviceAddress vertex_buffer_address = getBufferDeviceAddress(context, vertex_buffer.buffer);
        VkDeviceAddress index_buffer_address = getBufferDeviceAddress(context, index_buffer.buffer);

        VkAccelerationStructureGeometryTrianglesDataKHR triangles = nvvk::make<VkAccelerationStructureGeometryTrianglesDataKHR>();
        triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triangles.vertexData.deviceAddress = vertex_buffer_address;
        triangles.vertexStride = 3 * sizeof(float);
        triangles.maxVertex = static_cast<uint32_t>(obj_vertices.size() / 3 - 1);
        triangles.indexType = VK_INDEX_TYPE_UINT32;
        triangles.indexData.deviceAddress = index_buffer_address;
        triangles.transformData.deviceAddress = 0;

        VkAccelerationStructureGeometryKHR geometry = nvvk::make<VkAccelerationStructureGeometryKHR>();
        geometry.geometry.triangles = triangles;
        geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR | VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
        blas.asGeometry.push_back(geometry);

        VkAccelerationStructureBuildRangeInfoKHR offset_info;
        offset_info.firstVertex = 0;
        offset_info.primitiveCount = static_cast<uint32_t>(obj_vertices.size() / 3);
        offset_info.primitiveOffset = 0;
        offset_info.transformOffset = 0;
        blas.asBuildOffsetInfo.push_back(offset_info);

        blases.push_back(blas);
    }

    nvvk::RaytracingBuilderKHR ray_tracing_builder;
    ray_tracing_builder.setup(context, &allocator, context.m_queueGCT);
    ray_tracing_builder.buildBlas(blases, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);

    // create instance pointing to blas, & build it into a tlas
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    std::default_random_engine rand_engine;
    std::uniform_real_distribution<float> uniform_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> uniform_int_dist(0, 8);
    for (int x = -10; x <= 10; ++x)
    {
        for (int y = -10; y <= 10; ++y)
        {
            glm::mat4 transform = glm::translate(glm::vec3(0.0f, -1.0f, 0.0f));
            transform = glm::rotate(uniform_dist(rand_engine), glm::vec3(1.0f, 0.0f, 0.0f)) * transform;
            transform = glm::rotate(uniform_dist(rand_engine), glm::vec3(0.0f, 1.0f, 0.0f)) * transform;
            transform = glm::scale(glm::vec3(1.0f / 2.7f)) * transform;
            transform = glm::translate(glm::vec3(float(x), float(y), 0.0f)) * transform;

            VkAccelerationStructureInstanceKHR instance{};
            instance.accelerationStructureReference = ray_tracing_builder.getBlasDeviceAddress(0);
            instance.transform = nvvk::toTransformMatrixKHR(transform);
            instance.instanceCustomIndex = 0;
            instance.instanceShaderBindingTableRecordOffset = uniform_int_dist(rand_engine);
            instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            instance.mask = 0xFF;
            instances.push_back(instance);
        }
    }

    ray_tracing_builder.buildTlas(instances, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);

    // bindings:
    // 0 - image buffer
    // 1 - acceleration structure (tlas)
    // 2 - vertex buffer
    // 3 - index buffer
    nvvk::DescriptorSetContainer descriptor_set_container(context);
    descriptor_set_container.addBinding(BINDING_IMAGEDATA, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR); // image
    descriptor_set_container.addBinding(BINDING_TLAS, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR); // as
    descriptor_set_container.addBinding(BINDING_VERTICES, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR); // vertex
    descriptor_set_container.addBinding(BINDING_INDICES, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR); // index
    descriptor_set_container.initLayout();

    // create descriptor pool
    descriptor_set_container.initPool(1);
    // create pipeline layout
    static_assert(sizeof(PushConstants) % 4 == 0, "Push constant mise must be a multple of 4");
    VkPushConstantRange push_constant_range;
    push_constant_range.stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    push_constant_range.offset = 0;
    push_constant_range.size = sizeof(PushConstants);
    descriptor_set_container.initPipeLayout(1, &push_constant_range);

    // write values into descriptor set
    std::array<VkWriteDescriptorSet, 4> write_descriptor_sets;

    // image
    VkDescriptorImageInfo descriptor_image_info{};
    descriptor_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    descriptor_image_info.imageView = image_view;
    write_descriptor_sets[0] = descriptor_set_container.makeWrite(0, BINDING_IMAGEDATA, &descriptor_image_info);

    // as
    VkWriteDescriptorSetAccelerationStructureKHR descriptor_as = nvvk::make<VkWriteDescriptorSetAccelerationStructureKHR>();
    VkAccelerationStructureKHR tlas_copy = ray_tracing_builder.getAccelerationStructure();
    descriptor_as.accelerationStructureCount = 1;
    descriptor_as.pAccelerationStructures = &tlas_copy;
    write_descriptor_sets[1] = descriptor_set_container.makeWrite(0, BINDING_TLAS, &descriptor_as);

    // vertex
    VkDescriptorBufferInfo vertex_descriptor_buffer_info{};
    vertex_descriptor_buffer_info.buffer = vertex_buffer.buffer;
    vertex_descriptor_buffer_info.range = VK_WHOLE_SIZE;
    write_descriptor_sets[2] = descriptor_set_container.makeWrite(0, BINDING_VERTICES, &vertex_descriptor_buffer_info);

    // index
    VkDescriptorBufferInfo index_descriptor_buffer_info{};
    index_descriptor_buffer_info.buffer = index_buffer.buffer;
    index_descriptor_buffer_info.range = VK_WHOLE_SIZE;
    write_descriptor_sets[3] = descriptor_set_container.makeWrite(0, BINDING_INDICES, &index_descriptor_buffer_info);

    vkUpdateDescriptorSets(context, write_descriptor_sets.size(), write_descriptor_sets.data(), 0, nullptr);

    const size_t NUM_C_HIT_SHADERS = 9;
    std::array<VkShaderModule, 2 + NUM_C_HIT_SHADERS> modules;
    modules[0] = nvvk::createShaderModule(context, nvh::loadFile("shaders/raytrace.rgen.glsl.spv", true, search_paths));
    debug_util.setObjectName(modules[0], "ray_gen_module");
    modules[1] = nvvk::createShaderModule(context, nvh::loadFile("shaders/raytrace.rmiss.glsl.spv", true, search_paths));
    debug_util.setObjectName(modules[1], "ray_miss_module");
    for (int closest_hit_index = 0; closest_hit_index < NUM_C_HIT_SHADERS; ++closest_hit_index)
    {
        const int module_index = 2 + closest_hit_index;
        const std::string filename = "shaders/material" + std::to_string(closest_hit_index) + ".rchit.glsl.spv";
        modules[module_index] = nvvk::createShaderModule(context, nvh::loadFile(filename, true, search_paths));

        const std::string debug_name = "material" + std::to_string(closest_hit_index) + "_module";
        debug_util.setObjectName(modules[module_index], debug_name);
    }

    // create sbt and ray tracing pipeline
    VkPipeline rt_pipeline;
    nvvk::Buffer rt_sbt_buffer;
    {
        std::array<VkPipelineShaderStageCreateInfo, 2 + NUM_C_HIT_SHADERS> stages;

        // stage 0 - raygen
        stages[0] = nvvk::make<VkPipelineShaderStageCreateInfo>();
        stages[0].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        stages[0].module = modules[0];
        stages[0].pName = "main";

        // stage 1 - miss
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_MISS_BIT_KHR;
        stages[1].module = modules[1];

        // stage 2 - closest hit
        for (int closest_hit_index = 0; closest_hit_index < NUM_C_HIT_SHADERS; ++closest_hit_index)
        {
            const int module_index = 2 + closest_hit_index;
            stages[module_index] = stages[0];
            stages[module_index].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
            stages[module_index].module = modules[module_index];
        }

        std::array<VkRayTracingShaderGroupCreateInfoKHR, 2 + NUM_C_HIT_SHADERS> groups;

        // ray gen region
        // group 0 - points to stage 0
        groups[0] = nvvk::make<VkRayTracingShaderGroupCreateInfoKHR>();
        groups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[0].generalShader = 0; // index of ray gen, miss, or callable in stages

        // ray miss region
        // group 1 - points to stage 1
        groups[1] = nvvk::make<VkRayTracingShaderGroupCreateInfoKHR>();
        groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[1].generalShader = 1;

        // closest hit region
        // group n - use stage n as closest hit shader
        for (int closest_hit_index = 0; closest_hit_index < NUM_C_HIT_SHADERS; ++closest_hit_index)
        {
            const int module_index = 2 + closest_hit_index;
            groups[module_index] = nvvk::make<VkRayTracingShaderGroupCreateInfoKHR>();
            groups[module_index].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
            groups[module_index].closestHitShader = module_index;
        }

        // describe ray tracing pipeline
        VkRayTracingPipelineCreateInfoKHR pipeline_create_info = nvvk::make<VkRayTracingPipelineCreateInfoKHR>();
        pipeline_create_info.flags = 0;
        pipeline_create_info.stageCount = static_cast<uint32_t>(stages.size());
        pipeline_create_info.pStages = stages.data();
        pipeline_create_info.groupCount = static_cast<uint32_t>(groups.size());
        pipeline_create_info.pGroups = groups.data();
        pipeline_create_info.maxPipelineRayRecursionDepth = 1;
        pipeline_create_info.layout = descriptor_set_container.getPipeLayout();
        NVVK_CHECK(vkCreateRayTracingPipelinesKHR(context, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pipeline_create_info, nullptr, &rt_pipeline));
        debug_util.setObjectName(rt_pipeline, "rt_pipeline");

        // create and write shader binding table
        std::vector<uint8_t> cpu_shader_handle_storage(sbt_header_size * groups.size());
        NVVK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(context, rt_pipeline, 0, static_cast<uint32_t>(groups.size()), cpu_shader_handle_storage.size(), cpu_shader_handle_storage.data()));

        // allocate shader binding table
        const uint32_t sbt_size = static_cast<uint32_t>(sbt_stride * groups.size());
        rt_sbt_buffer = allocator.createBuffer(sbt_size, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        debug_util.setObjectName(rt_sbt_buffer.buffer, "rt_sbt_buffer");
        // copy shader group handles to sbt
        uint8_t* mapped_sbt = reinterpret_cast<uint8_t*>(allocator.map(rt_sbt_buffer));
        for (size_t group_index = 0; group_index < groups.size(); ++group_index)
        {
            memcpy(&mapped_sbt[group_index * sbt_stride], &cpu_shader_handle_storage[group_index * sbt_header_size], sbt_header_size);
        }
        allocator.finalizeAndReleaseStaging();
    }

    VkStridedDeviceAddressRegionKHR sbt_raygen_region, sbt_miss_region, sbt_hit_region, sbt_callable_region;
    const VkDeviceAddress sbt_start_address = getBufferDeviceAddress(context, rt_sbt_buffer.buffer);
    {
        // ray gen shader region
        sbt_raygen_region.deviceAddress = sbt_start_address;
        sbt_raygen_region.stride = sbt_stride;
        sbt_raygen_region.size = sbt_stride; // number of bytes long (1 group)

        sbt_miss_region = sbt_raygen_region;
        sbt_miss_region.deviceAddress = sbt_start_address + sbt_stride;
        sbt_miss_region.size = sbt_stride;

        sbt_hit_region = sbt_raygen_region;
        sbt_hit_region.deviceAddress = sbt_start_address + 2 * sbt_stride;
        sbt_hit_region.size = sbt_stride * NUM_C_HIT_SHADERS;

        sbt_callable_region = sbt_raygen_region;
        sbt_callable_region.size = 0;
    }

    const uint32_t NUM_SAMPLE_BATCHES = 32;
    for (uint32_t sample_batch = 0; sample_batch < NUM_SAMPLE_BATCHES; ++sample_batch)
    {
        // create and start recording command buffer
        VkCommandBuffer cmd_buffer = allocateAndBeginOneTimeCommandBuffer(context, cmd_pool);

        // bind pipeline
        vkCmdBindPipeline(cmd_buffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rt_pipeline);

        // bind descriptor set
        VkDescriptorSet descriptor_set = descriptor_set_container.getSet(0);
        vkCmdBindDescriptorSets(cmd_buffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, descriptor_set_container.getPipeLayout(), 0, 1, &descriptor_set, 0, nullptr);

        // send push constants to GPU
        push_constants.sample_batch = sample_batch;
        vkCmdPushConstants(cmd_buffer, descriptor_set_container.getPipeLayout(), VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(PushConstants), &push_constants);

        // run ray tracing pipeline
        vkCmdTraceRaysKHR(cmd_buffer, &sbt_raygen_region, &sbt_miss_region, &sbt_hit_region, &sbt_callable_region, render_width, render_height, 1);

        if (sample_batch == NUM_SAMPLE_BATCHES - 1) // on the last batch
        {
            // transition image from GENERAL to TRANSFER_SRC_OPTIMAL
            const VkAccessFlags src_accesses = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            const VkAccessFlags dst_accesses = VK_ACCESS_TRANSFER_READ_BIT;
            const VkPipelineStageFlags src_stages = nvvk::makeAccessMaskPipelineStageFlags(src_accesses);
            const VkPipelineStageFlags dst_stages = nvvk::makeAccessMaskPipelineStageFlags(dst_accesses);
            VkImageMemoryBarrier barrier = nvvk::makeImageMemoryBarrier(image.image, src_accesses, dst_accesses, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            vkCmdPipelineBarrier(cmd_buffer, src_stages, dst_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

            // copy image (TRANSFER_DST_OPTIMAL) to image_linear (TRANSFER_DST_OPTIMAL)
            {
                VkImageCopy region;
                region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                region.srcSubresource.baseArrayLayer = 0;
                region.srcSubresource.layerCount = 1;
                region.srcSubresource.mipLevel = 0;
                region.srcOffset = { 0, 0, 0 };
                region.dstSubresource = region.srcSubresource;
                region.dstOffset = { 0, 0, 0 };
                // copy entire image
                region.extent = { render_width, render_height, 1 };
                vkCmdCopyImage(cmd_buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_linear.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            }

            // flush GPU caches so CPU can read the data by using a memory barrier
            VkMemoryBarrier memory_barrier = nvvk::make<VkMemoryBarrier>();
            memory_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            memory_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &memory_barrier, 0, nullptr, 0, nullptr);
        }

        // end recording, submit, wait for gpu to finish
        endSubmitWaitFreeCommandBuffer(context, context.m_queueGCT, cmd_pool, cmd_buffer);

        nvprintf("Rendered sample batch index %d. \n", sample_batch);
    }

    // read data from GPU
    void* data = allocator.map(image_linear);
    stbi_write_hdr("out.hdr", render_width, render_height, 4, reinterpret_cast<float*>(data));
    allocator.unmap(image_linear);

    allocator.destroy(rt_sbt_buffer);
    vkDestroyPipeline(context, rt_pipeline, nullptr);
    for (VkShaderModule& shader_module : modules)
        vkDestroyShaderModule(context, shader_module, nullptr);
    descriptor_set_container.deinit();

    ray_tracing_builder.destroy();
    allocator.destroy(vertex_buffer);
    allocator.destroy(index_buffer);

    vkDestroyCommandPool(context, cmd_pool, nullptr);

    allocator.destroy(image_linear);
    vkDestroyImageView(context, image_view, nullptr);
    allocator.destroy(image);
    allocator.deinit();
    context.deinit();
}

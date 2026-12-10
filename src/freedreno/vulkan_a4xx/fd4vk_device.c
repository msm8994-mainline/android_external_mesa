/*
 * Copyright © 2026 davigamer987
 * SPDX-License-Identifier: MIT
 *
 * Vulkan driver for Adreno 4xx: instance, physical device, device, memory
 * and buffers.
 */

#include <fcntl.h>
#include <string.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#include <xf86drm.h>

#include "fd4vk_private.h"
#include "drm/freedreno_priv.h"

#include "vk_android.h"

#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
#include <vndk/hardware_buffer.h>
#endif
#include "vk_drm_syncobj.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "ir3/ir3_compiler.h"
#include "util/os_misc.h"

static const struct vk_instance_extension_table fd4vk_instance_extensions = {
   .KHR_get_physical_device_properties2 = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_external_memory_capabilities = true,
};

/* Instance */

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                           uint32_t *pPropertyCount,
                                           VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &fd4vk_instance_extensions, pPropertyCount, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = FD4VK_API_VERSION;
   return VK_SUCCESS;
}

static VkResult fd4vk_physical_device_try_create(
   struct vk_instance *vk_instance, struct _drmDevice *drm_device,
   struct vk_physical_device **out);
static void fd4vk_physical_device_destroy(struct vk_physical_device *vk_pdev);

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkInstance *pInstance)
{
   struct fd4vk_instance *instance;
   VkResult result;

   if (!pAllocator)
      pAllocator = vk_default_allocator();

   instance = vk_zalloc(pAllocator, sizeof(*instance), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &fd4vk_instance_entrypoints, true);

   result = vk_instance_init(&instance->vk, &fd4vk_instance_extensions,
                             &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return vk_error(NULL, result);
   }

   instance->vk.physical_devices.try_create_for_drm =
      fd4vk_physical_device_try_create;
   instance->vk.physical_devices.destroy = fd4vk_physical_device_destroy;

   *pInstance = fd4vk_instance_to_handle(instance);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyInstance(VkInstance _instance,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_instance, instance, _instance);

   if (!instance)
      return;

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
fd4vk_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(fd4vk_instance, instance, _instance);
   return vk_instance_get_proc_addr(instance ? &instance->vk : NULL,
                                    &fd4vk_instance_entrypoints, pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return fd4vk_GetInstanceProcAddr(instance, pName);
}

/* Physical device */

static void
fd4vk_get_device_extensions(struct vk_device_extension_table *ext)
{
   *ext = (struct vk_device_extension_table) {
      .KHR_bind_memory2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_maintenance1 = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_synchronization2 = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .EXT_external_memory_dma_buf = true,
      /* Promoted to 1.1 */
      .KHR_descriptor_update_template = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_buffer_device_address = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .KHR_vulkan_memory_model = true,
      .EXT_inline_uniform_block = true,
      .KHR_maintenance4 = true,
      .KHR_multiview = true,
      .KHR_relaxed_block_layout = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_shader_draw_parameters = true,
      .KHR_storage_buffer_storage_class = true,
      /* Promoted to 1.2 */
      .KHR_create_renderpass2 = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_driver_properties = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_spirv_1_4 = true,
      .KHR_timeline_semaphore = true,
      .KHR_uniform_buffer_standard_layout = true,
      .EXT_host_query_reset = true,
      .EXT_separate_stencil_usage = true,
      .EXT_ycbcr_image_arrays = true,
      /* Promoted to 1.3 */
      .KHR_copy_commands2 = true,
      .KHR_dynamic_rendering = true,
      .KHR_format_feature_flags2 = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_private_data = true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_subgroup_size_control = true,
      .KHR_shader_integer_dot_product = true,
      /* Others */
      .KHR_index_type_uint8 = true,
      .EXT_index_type_uint8 = true,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
      .ANDROID_native_buffer = true,
      .ANDROID_external_memory_android_hardware_buffer = true,
      .EXT_queue_family_foreign = true,
#endif
   };
}

static void
fd4vk_get_features(struct vk_features *f)
{
   *f = (struct vk_features) {
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = true,
      .depthBiasClamp = true,
      .fillModeNonSolid = true,
      .largePoints = true,
      .samplerAnisotropy = true,
      .sampleRateShading = true,
      .textureCompressionETC2 = true,
      .textureCompressionASTC_LDR = true,
      .textureCompressionBC = true,
      .wideLines = true,
      .occlusionQueryPrecise = true,
      .fragmentStoresAndAtomics = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderImageGatherExtended = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,

      /* Vulkan 1.1 */
      .multiview = true,
      .samplerYcbcrConversion = true,
      .shaderDrawParameters = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .imagelessFramebuffer = true,
      .uniformBufferStandardLayout = true,
      .shaderSubgroupExtendedTypes = true,
      .separateDepthStencilLayouts = true,
      .hostQueryReset = true,
      .timelineSemaphore = true,

      .synchronization2 = true,
      .dynamicRendering = true,
      .shaderTerminateInvocation = true,
      .shaderZeroInitializeWorkgroupMemory = true,
      .extendedDynamicState = true,
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = true,
      .privateData = true,
      .indexTypeUint8 = true,
      .ycbcrImageArrays = true,
      .bufferDeviceAddress = true,
      /* ir3 encodes demote as kill, which leaves the quad's other
       * invocations running for derivatives */
      .shaderDemoteToHelperInvocation = true,
      /* SPIR-V scopes and semantics; ir3 orders memory with its barriers */
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .inlineUniformBlock = true,
      .pipelineCreationCacheControl = true,
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,
      /* lowered to integer ALU by spirv_to_nir (no dot instructions on
       * A4xx), none of them accelerated */
      .shaderIntegerDotProduct = true,

      /* Vulkan 1.3 */
      .maintenance4 = true,
   };
}

static void
fd4vk_get_properties(struct fd4vk_physical_device *pdev,
                     struct vk_properties *p)
{
   *p = (struct vk_properties) {
      .apiVersion = FD4VK_API_VERSION,
      .driverVersion = vk_get_driver_version(),
      .vendorID = 0x5143,
      .deviceID = pdev->dev_id.chip_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,

      /* Vulkan 1.0 required limits, lifted where the A4xx GL driver goes
       * further */
      .maxImageDimension1D = 16384,
      .maxImageDimension2D = 16384,
      .maxImageDimension3D = 2048,
      .maxImageDimensionCube = 16384,
      .maxImageArrayLayers = 256,
      .maxTexelBufferElements = 65536,
      .maxUniformBufferRange = 16384,
      .maxStorageBufferRange = 1u << 27,
      .maxPushConstantsSize = 128,
      .maxMemoryAllocationCount = 4096,
      .maxSamplerAllocationCount = 4000,
      .bufferImageGranularity = 4096,
      .maxBoundDescriptorSets = 4,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = 12,
      .maxPerStageDescriptorStorageBuffers = 4,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = 4,
      .maxPerStageDescriptorInputAttachments = 4,
      .maxPerStageResources = 128,
      .maxDescriptorSetSamplers = 96,
      .maxDescriptorSetUniformBuffers = 72,
      .maxDescriptorSetUniformBuffersDynamic = 8,
      .maxDescriptorSetStorageBuffers = 24,
      .maxDescriptorSetStorageBuffersDynamic = 4,
      .maxDescriptorSetSampledImages = 96,
      .maxDescriptorSetStorageImages = 24,
      .maxDescriptorSetInputAttachments = 4,
      .maxVertexInputAttributes = 16,
      .maxVertexInputBindings = 16,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 64,
      .maxFragmentInputComponents = 64,
      .maxFragmentOutputAttachments = FD4VK_MAX_RTS,
      .maxFragmentCombinedOutputResources = FD4VK_MAX_RTS + 8,
      .maxComputeSharedMemorySize = 16384,
      .maxComputeWorkGroupCount = { 65535, 65535, 65535 },
      .maxComputeWorkGroupInvocations = 512,
      .maxComputeWorkGroupSize = { 512, 512, 64 },
      .subPixelPrecisionBits = 4,
      .subTexelPrecisionBits = 4,
      .mipmapPrecisionBits = 4,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = UINT32_MAX,
      .maxSamplerLodBias = 2.0f,
      .maxSamplerAnisotropy = 16.0f,
      .maxViewports = 1,
      .maxViewportDimensions = { 16384, 16384 },
      .viewportBoundsRange = { -32768.0f, 32767.0f },
      .minMemoryMapAlignment = 4096,
      .minTexelBufferOffsetAlignment = 64,
      .minUniformBufferOffsetAlignment = 64,
      .minStorageBufferOffsetAlignment = 64,
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -32,
      .maxTexelGatherOffset = 31,
      .maxFramebufferWidth = 16384,
      .maxFramebufferHeight = 16384,
      .maxFramebufferLayers = 256,
      .framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .maxColorAttachments = FD4VK_MAX_RTS,
      .sampledImageColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .sampledImageDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .sampledImageStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxSampleMaskWords = 1,
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.4375f,
      .subPixelInterpolationOffsetBits = 4,
      .discreteQueuePriorities = 2,
      .pointSizeRange = { 1.0f, 4092.0f },
      /* GRAS_SU_MODE_CONTROL.LINEHALFWIDTH: 8 bits, 2 of them fractional */
      .lineWidthRange = { 1.0f, 127.5f },
      .pointSizeGranularity = 0.0625f,
      .lineWidthGranularity = 0.5f,
      .optimalBufferCopyOffsetAlignment = 64,
      .optimalBufferCopyRowPitchAlignment = 64,
      .nonCoherentAtomSize = 64,
      /* GPU cycles at the highest clock, as the A4xx GL driver counts */
      .timestampComputeAndGraphics = true,
      .timestampPeriod = pdev->max_freq ? 1e9f / pdev->max_freq : 1.0f,

      /* Vulkan 1.1: subgroups are one invocation wide */
      .subgroupSize = 1,
      /* the stages fd4vk runs: no geometry or tessellation */
      .subgroupSupportedStages = VK_SHADER_STAGE_VERTEX_BIT |
                                 VK_SHADER_STAGE_FRAGMENT_BIT |
                                 VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                     VK_SUBGROUP_FEATURE_VOTE_BIT,
      .subgroupQuadOperationsInAllStages = false,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES,
      .maxMultiviewViewCount = 8,
      .maxMultiviewInstanceIndex = (1u << 27) - 1,
      .protectedNoFault = false,
      .maxPerSetDescriptors = 1024,
      .maxMemoryAllocationSize = 1ull << 31,

      /* Vulkan 1.3 */
      .maxBufferSize = 1ull << 31,
      /* subgroups are one invocation wide, in every stage */
      .minSubgroupSize = 1,
      .maxSubgroupSize = 1,
      .maxComputeWorkgroupSubgroups = 128,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,
      /* inline uniform blocks are UBOs in the descriptor set's memory */
      .maxInlineUniformBlockSize = 256,
      .maxPerStageDescriptorInlineUniformBlocks = 4,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4,
      .maxDescriptorSetInlineUniformBlocks = 4,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4,
      .maxInlineUniformTotalSize = 1024,
      /* texel buffers: any 64-byte aligned offset (the texture base
       * alignment), not single texels */
      .storageTexelBufferOffsetAlignmentBytes = 64,
      .storageTexelBufferOffsetSingleTexelAlignment = false,
      .uniformTexelBufferOffsetAlignmentBytes = 64,
      .uniformTexelBufferOffsetSingleTexelAlignment = false,
      /* VkPhysicalDeviceShaderIntegerDotProductProperties: none accelerated
       * (all false, the zero initialisation) */

      /* Vulkan 1.2 */
      .driverID = VK_DRIVER_ID_MESA_TURNIP,
      .conformanceVersion = { 1, 4, 0, 0 },
      .denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .independentResolveNone = true,
      .independentResolve = true,
      .filterMinmaxSingleComponentFormats = false,
      .filterMinmaxImageComponentMapping = false,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
   };
   snprintf(p->driverName, sizeof(p->driverName), "fd4vk");
   snprintf(p->driverInfo, sizeof(p->driverInfo), "Mesa " PACKAGE_VERSION);

   snprintf(p->deviceName, sizeof(p->deviceName), "Adreno (TM) %u",
            pdev->dev_id.gpu_id);
   memset(p->pipelineCacheUUID, 0, sizeof(p->pipelineCacheUUID));

   /* Vulkan 1.1 IDs: the chip, and this driver */
   memset(p->deviceUUID, 0, sizeof(p->deviceUUID));
   memcpy(p->deviceUUID, &pdev->dev_id.chip_id,
          MIN2(sizeof(pdev->dev_id.chip_id), sizeof(p->deviceUUID)));
   memset(p->driverUUID, 0, sizeof(p->driverUUID));
   memcpy(p->driverUUID, "fd4vk-a4xx", 10);
}

static VkResult
fd4vk_physical_device_try_create(struct vk_instance *vk_instance,
                                 struct _drmDevice *drm_device,
                                 struct vk_physical_device **out)
{
   struct fd4vk_instance *instance =
      container_of(vk_instance, struct fd4vk_instance, vk);
   struct fd4vk_physical_device *pdev;
   VkResult result;

   if (!(drm_device->available_nodes & (1 << DRM_NODE_RENDER)) ||
       drm_device->bustype != DRM_BUS_PLATFORM)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   int fd = open(drm_device->nodes[DRM_NODE_RENDER], O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   drmVersionPtr version = drmGetVersion(fd);
   bool is_msm = version && !strcmp(version->name, "msm");
   drmFreeVersion(version);
   if (!is_msm) {
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   struct fd_device *dev = fd_device_new_dup(fd);
   close(fd);
   if (!dev)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   struct fd_pipe *pipe = fd_pipe_new(dev, FD_PIPE_3D);
   if (!pipe) {
      fd_device_del(dev);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   const struct fd_dev_id *id = fd_pipe_dev_id(pipe);
   if (fd_dev_gen(id) != 4) {
      fd_pipe_del(pipe);
      fd_device_del(dev);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   pdev = vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      fd_pipe_del(pipe);
      fd_device_del(dev);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   pdev->dev = dev;
   pdev->fd = fd_device_fd(dev);
   pdev->dev_id = *id;
   fd_pipe_get_param(pipe, FD_GMEM_SIZE, &pdev->gmem_size);
   if (fd_pipe_get_param(pipe, FD_MAX_FREQ, &pdev->max_freq))
      pdev->max_freq = 0;
   fd_pipe_del(pipe);

   uint64_t total = 0;
   os_get_total_physical_memory(&total);
   /* Leave a quarter to the rest of the system */
   pdev->heap_size = total * 3 / 4;

   const struct ir3_compiler_options compiler_options = { 0 };
   pdev->compiler = ir3_compiler_create(dev, &pdev->dev_id,
                                        fd_dev_info_raw(&pdev->dev_id),
                                        &compiler_options);
   if (!pdev->compiler) {
      fd_device_del(dev);
      vk_free(&instance->vk.alloc, pdev);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   /* Spilling and large temporaries go to private memory (ldp/stp), which
    * fd4vk sets up for A4XX (ir3 leaves it to drivers from A5XX on) */
   pdev->compiler->has_pvtmem = true;

   pdev->syncobj_type = vk_drm_syncobj_get_type(pdev->fd);
   pdev->sync_types[0] = &pdev->syncobj_type;
   pdev->sync_types[1] = NULL;

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &fd4vk_physical_device_entrypoints, true);

   struct vk_device_extension_table exts;
   struct vk_features features;
   struct vk_properties props;
   fd4vk_get_device_extensions(&exts);
   fd4vk_get_features(&features);
   fd4vk_get_properties(pdev, &props);

   result = vk_physical_device_init(&pdev->vk, &instance->vk, &exts,
                                    &features, &props, &dispatch_table);
   if (result != VK_SUCCESS) {
      fd_device_del(dev);
      vk_free(&instance->vk.alloc, pdev);
      return result;
   }

   pdev->vk.supported_sync_types = pdev->sync_types;

   *out = &pdev->vk;
   return VK_SUCCESS;
}

static void
fd4vk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct fd4vk_physical_device *pdev =
      container_of(vk_pdev, struct fd4vk_physical_device, vk);

   vk_physical_device_finish(&pdev->vk);
   ir3_compiler_destroy(pdev->compiler);
   fd_device_del(pdev->dev);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

static const VkQueueFamilyProperties fd4vk_queue_family = {
   .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                 VK_QUEUE_TRANSFER_BIT,
   .queueCount = FD4VK_QUEUE_COUNT,
   .timestampValidBits = 64,
   .minImageTransferGranularity = { 1, 1, 1 },
};

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties, pQueueFamilyPropertyCount);

   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p)
   {
      p->queueFamilyProperties = fd4vk_queue_family;
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(fd4vk_physical_device, pdev, physicalDevice);
   VkPhysicalDeviceMemoryProperties *p = &pMemoryProperties->memoryProperties;

   /* Unified memory: one heap, one type, write-combined CPU mappings */
   p->memoryHeapCount = 1;
   p->memoryHeaps[0] = (VkMemoryHeap) {
      .size = pdev->heap_size,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };
   p->memoryTypeCount = 1;
   p->memoryTypes[0] = (VkMemoryType) {
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      .heapIndex = 0,
   };
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount, VkSparseImageFormatProperties2 *pProperties)
{
   *pPropertyCount = 0;
}

/* Device */

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateDevice(VkPhysicalDevice physicalDevice,
                   const VkDeviceCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkDevice *pDevice)
{
   VK_FROM_HANDLE(fd4vk_physical_device, pdev, physicalDevice);
   struct fd4vk_device *device;
   VkResult result;

   device = vk_zalloc2(&pdev->vk.instance->alloc, pAllocator, sizeof(*device),
                       8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Secondary command buffers record their commands, which
    * vkCmdExecuteCommands replays through command_dispatch_table */
   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &vk_cmd_enqueue_unless_primary_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &fd4vk_device_entrypoints, false);

   result = vk_device_init(&device->vk, &pdev->vk, &dispatch_table,
                           pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, device);
      return result;
   }

   device->pdev = pdev;
   device->dev = pdev->dev;
   vk_device_dispatch_table_from_entrypoints(
      &device->cmd_dispatch, &fd4vk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(
      &device->cmd_dispatch, &vk_common_device_entrypoints, false);
   device->vk.command_dispatch_table = &device->cmd_dispatch;
   vk_device_set_drm_fd(&device->vk, pdev->fd);
   device->vk.command_buffer_ops = &fd4vk_cmd_buffer_ops;
   simple_mtx_init(&device->meta_lock, mtx_plain);
   simple_mtx_init(&device->pvt_lock, mtx_plain);
   util_dynarray_init(&device->pvt_old, NULL);
   simple_mtx_init(&device->submit_lock, mtx_plain);
   simple_mtx_init(&device->bda_lock, mtx_plain);
   list_inithead(&device->bda_mems);
   device->pvt_bo = fd_bo_new(device->dev, 0x4000, 0, "vk pvt mem");
   device->vsc_bo = fd_bo_new(device->dev, 0x10000, 0, "vk vsc");
   device->shader_heap = fd_bo_heap_new(device->dev, FD_BO_GPUREADONLY);
   if (!device->pvt_bo || !device->vsc_bo || !device->shader_heap) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto fail_device;
   }
   /* Without the VSC pipe buffers every tile is rendered unbinned */
   device->vsc_pipe_bo = fd_bo_new(device->dev, FD4VK_VSC_PIPE_OFFSET(8),
                                   0, "vk vsc pipes");
   device->no_binning = !device->vsc_pipe_bo;

   device->pipe = fd_pipe_new(device->dev, FD_PIPE_3D);
   if (!device->pipe) {
      result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
      goto fail_device;
   }

   /* One queue family */
   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *qci = &pCreateInfo->pQueueCreateInfos[i];
      for (uint32_t q = 0; q < qci->queueCount &&
                           device->queue_count < FD4VK_QUEUE_COUNT; q++) {
         struct fd4vk_queue *queue = &device->queues[device->queue_count];
         result = vk_queue_init(&queue->vk, &device->vk, qci, q);
         if (result != VK_SUCCESS)
            goto fail_queues;
         queue->last_fence_fd = -1;
         queue->pipe = device->pipe;
         queue->vk.driver_submit = fd4vk_queue_submit;
         device->queue_count++;
      }
   }

   *pDevice = fd4vk_device_to_handle(device);
   return VK_SUCCESS;

fail_queues:
   for (uint32_t q = 0; q < device->queue_count; q++)
      vk_queue_finish(&device->queues[q].vk);
   fd_pipe_del(device->pipe);
fail_device:
   if (device->pvt_bo)
      for (unsigned i = 0; i < ARRAY_SIZE(device->pvt); i++)
      if (device->pvt[i].bo)
         fd_bo_del(device->pvt[i].bo);
   util_dynarray_foreach (&device->pvt_old, struct fd_bo *, bo)
      fd_bo_del(*bo);
   util_dynarray_fini(&device->pvt_old);
   simple_mtx_destroy(&device->pvt_lock);
   fd_bo_del(device->pvt_bo);
   if (device->vsc_bo)
      fd_bo_del(device->vsc_bo);
   if (device->vsc_pipe_bo)
      fd_bo_del(device->vsc_pipe_bo);
   if (device->shader_heap)
      fd_bo_heap_destroy(device->shader_heap);
   simple_mtx_destroy(&device->meta_lock);
   simple_mtx_destroy(&device->submit_lock);
   vk_device_finish(&device->vk);
   vk_free(&device->vk.alloc, device);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);

   if (!device)
      return;

   for (uint32_t q = 0; q < device->queue_count; q++) {
      vk_queue_finish(&device->queues[q].vk);
      if (device->queues[q].last_fence_fd >= 0)
         close(device->queues[q].last_fence_fd);
   }
   fd4vk_gfx_meta_finish(device);
   fd4vk_meta_finish(device);
   fd_bo_del(device->pvt_bo);
   fd_bo_del(device->vsc_bo);
   if (device->vsc_pipe_bo)
      fd_bo_del(device->vsc_pipe_bo);
   fd_bo_heap_destroy(device->shader_heap);
   fd_pipe_del(device->pipe);
   simple_mtx_destroy(&device->meta_lock);
   simple_mtx_destroy(&device->submit_lock);
   vk_device_finish(&device->vk);
   vk_free(&device->vk.alloc, device);
}

/* Memory */

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_AllocateMemory(VkDevice _device,
                     const VkMemoryAllocateInfo *pAllocateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct fd4vk_device_memory *mem;

   if (pAllocateInfo->allocationSize > device->pdev->heap_size ||
       pAllocateInfo->allocationSize > UINT32_MAX)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   mem = vk_device_memory_create(&device->vk, pAllocateInfo, pAllocator,
                                 sizeof(*mem));
   if (!mem)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkImportMemoryFdInfoKHR *import =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (mem->vk.ahardware_buffer) {
      /* Imported, or allocated for export by the runtime: the buffer keeps
       * its fd */
      const native_handle_t *handle =
         AHardwareBuffer_getNativeHandle(mem->vk.ahardware_buffer);
      if (handle && handle->numFds > 0) {
         mem->bo = fd_bo_from_dmabuf(device->dev, handle->data[0]);
         mem->vk.size = lseek(handle->data[0], 0, SEEK_END);
      }
      if (!mem->bo) {
         vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }
   } else
#endif
   if (import && import->handleType) {
      mem->bo = fd_bo_from_dmabuf(device->dev, import->fd);
      if (mem->bo) {
         close(import->fd);
      } else {
         vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }
   } else {
      mem->bo = fd_bo_new(device->dev,
                          MAX2(pAllocateInfo->allocationSize, 4096),
                          FD_BO_HINT_BUFFER, "vk memory");
   }
   if (!mem->bo) {
      vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   const VkMemoryAllocateFlagsInfo *flags =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_ALLOCATE_FLAGS_INFO);
   if (flags && (flags->flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) {
      mem->bda = true;
      simple_mtx_lock(&device->bda_lock);
      list_addtail(&mem->bda_link, &device->bda_mems);
      simple_mtx_unlock(&device->bda_lock);
   }

   *pMem = fd4vk_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

/* External memory: dma-bufs (opaque fds are dma-bufs too) */
static const VkExternalMemoryProperties fd4vk_dmabuf_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
};

bool
fd4vk_external_memory_props(VkExternalMemoryHandleTypeFlagBits type,
                            VkExternalMemoryProperties *props)
{
   if (type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
       type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
      *props = fd4vk_dmabuf_props;
      return true;
   }
   *props = (VkExternalMemoryProperties) {
      .compatibleHandleTypes = type,
   };
   return false;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pInfo,
   VkExternalBufferProperties *pProps)
{
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (pInfo->handleType ==
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      vk_android_get_ahb_buffer_properties(physicalDevice, pInfo, pProps);
      return;
   }
#endif
   fd4vk_external_memory_props(pInfo->handleType,
                               &pProps->externalMemoryProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_GetMemoryFdKHR(VkDevice _device, const VkMemoryGetFdInfoKHR *pInfo,
                     int *pFd)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_device_memory, mem, pInfo->memory);
   int fd = fd_bo_dmabuf(mem->bo);
   if (fd < 0)
      return vk_error(device, VK_ERROR_TOO_MANY_OBJECTS);
   *pFd = fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_GetMemoryFdPropertiesKHR(VkDevice _device,
                               VkExternalMemoryHandleTypeFlagBits handleType,
                               int fd, VkMemoryFdPropertiesKHR *pProps)
{
   pProps->memoryTypeBits = 1;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory,
                                VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(fd4vk_device_memory, mem, memory);
   *pCommittedMemoryInBytes = mem->vk.size;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_FreeMemory(VkDevice _device, VkDeviceMemory _mem,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_device_memory, mem, _mem);

   if (!mem)
      return;

   if (mem->bda) {
      simple_mtx_lock(&device->bda_lock);
      list_del(&mem->bda_link);
      simple_mtx_unlock(&device->bda_lock);
   }
   fd_bo_del(mem->bo);
   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_MapMemory2KHR(VkDevice _device, const VkMemoryMapInfoKHR *pMemoryMapInfo,
                    void **ppData)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_device_memory, mem, pMemoryMapInfo->memory);

   if (!mem->map) {
      mem->map = fd_bo_map(mem->bo);
      if (!mem->map)
         return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }

   *ppData = (char *)mem->map + pMemoryMapInfo->offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_UnmapMemory2KHR(VkDevice _device,
                      const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   /* The mapping lives as long as the BO */
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_FlushMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                              const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_InvalidateMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                   const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

/* Buffers */

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateBuffer(VkDevice _device, const VkBufferCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct fd4vk_buffer *buffer;

   buffer = vk_buffer_create(&device->vk, pCreateInfo, pAllocator,
                             sizeof(*buffer));
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pBuffer = fd4vk_buffer_to_handle(buffer);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyBuffer(VkDevice _device, VkBuffer _buffer,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, _buffer);

   if (buffer)
      vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
}

static void
fd4vk_buffer_requirements(VkDeviceSize size, VkMemoryRequirements2 *req)
{
   req->memoryRequirements = (VkMemoryRequirements) {
      .size = align64(size, 64),
      .alignment = 64,
      .memoryTypeBits = 1,
   };

   vk_foreach_struct(ext, req->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *d = (void *)ext;
         d->prefersDedicatedAllocation = false;
         d->requiresDedicatedAllocation = false;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetBufferMemoryRequirements2(VkDevice _device,
                                   const VkBufferMemoryRequirementsInfo2 *pInfo,
                                   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(fd4vk_buffer, buffer, pInfo->buffer);
   fd4vk_buffer_requirements(buffer->vk.size, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetDeviceBufferMemoryRequirementsKHR(
   VkDevice _device, const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   fd4vk_buffer_requirements(pInfo->pCreateInfo->size, pMemoryRequirements);
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_BindBufferMemory2(VkDevice _device, uint32_t bindInfoCount,
                        const VkBindBufferMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(fd4vk_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(fd4vk_device_memory, mem, pBindInfos[i].memory);

      buffer->mem = mem;
      buffer->offset = pBindInfos[i].memoryOffset;
   }
   return VK_SUCCESS;
}

/* bufferDeviceAddress: the GPU address (32-bit on A4xx); no capture and
 * replay */
VKAPI_ATTR VkDeviceAddress VKAPI_CALL
fd4vk_GetBufferDeviceAddress(VkDevice device, const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(fd4vk_buffer, buffer, pInfo->buffer);
   if (!buffer->mem)
      return 0;
   return fd_bo_get_iova(buffer->mem->bo) + buffer->offset;
}

VKAPI_ATTR uint64_t VKAPI_CALL
fd4vk_GetBufferOpaqueCaptureAddress(VkDevice device, const VkBufferDeviceAddressInfo *pInfo)
{
   return 0;
}

VKAPI_ATTR uint64_t VKAPI_CALL
fd4vk_GetDeviceMemoryOpaqueCaptureAddress(VkDevice device,
                                          const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   return 0;
}

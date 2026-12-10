/*
 * Copyright © 2026 davigamer987
 * SPDX-License-Identifier: MIT
 *
 * Vulkan driver for Adreno 4xx: formats, images, image views and samplers.
 * Images use the linear layout of the A4xx GL driver (fd4_resource.c), and
 * the texture descriptors are built as fd4_texture.c and fd4_image.c do.
 */

#include "fd4vk_private.h"

#include "util/format/u_format.h"
#include "util/half_float.h"
#include "util/u_math.h"
#include "drm-uapi/drm_fourcc.h"
#include "vk_android.h"
#include "vk_format.h"
#include "vk_sampler.h"

#include "a4xx.xml.h"

#include "a4xx/fd4_format.h"

/* Formats */

enum pipe_format
fd4vk_pipe_format(VkFormat vk_format, VkImageAspectFlags aspect)
{
   enum pipe_format format = vk_format_to_pipe_format(vk_format);

   switch (format) {
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
         return PIPE_FORMAT_X24S8_UINT;
      if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
         return PIPE_FORMAT_Z24X8_UNORM;
      return format;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      /* Separate planes: Z32_FLOAT, then S8 */
      if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
         return PIPE_FORMAT_S8_UINT;
      if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
         return PIPE_FORMAT_Z32_FLOAT;
      return format;
   default:
      return format;
   }
}

/* The format the texture unit decodes: VK_FORMAT_B4G4R4A4_UNORM_PACK16 has
 * no A4XX format of its own, and is read as B4G4R4A4 with a swizzle; the
 * 10- and 12-bit formats in 16-bit containers (MSB aligned) read as 16-bit
 * UNORM */
static enum pipe_format
fd4vk_sample_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_A4R4G4B4_UNORM:
      return PIPE_FORMAT_B4G4R4A4_UNORM;
   case PIPE_FORMAT_X6R10_UNORM:
   case PIPE_FORMAT_X4R12_UNORM:
      return PIPE_FORMAT_R16_UNORM;
   case PIPE_FORMAT_X6R10X6G10_UNORM:
   case PIPE_FORMAT_X4R12X4G12_UNORM:
      return PIPE_FORMAT_R16G16_UNORM;
   default:
      return format;
   }
}

/* Packed 4:2:2 Y'CbCr, which the texture unit has no format for: sampled as
 * two planes on the same memory, luma through an R8G8 view of the full
 * width and chroma through an R8G8B8A8 view of half the width */
bool
fd4vk_format_is_packed_422(VkFormat vk_format)
{
   return vk_format == VK_FORMAT_G8B8G8R8_422_UNORM ||
          vk_format == VK_FORMAT_B8G8R8G8_422_UNORM;
}

/* The format multisampled images are kept in: GMEM stores samples of
 * formats under 32 bits wrongly (data duplicated, or a GPU hang), so those
 * formats get a 32-bit format with the same channel type, the extra
 * channels hidden by the view swizzle and dropped by resolves. */
enum pipe_format
fd4vk_ms_format(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_B4G4R4A4_UNORM:
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_A4B4G4R4_UNORM:
   case PIPE_FORMAT_R4G4B4A4_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
   case PIPE_FORMAT_R5G5B5A1_UNORM:
   case PIPE_FORMAT_A1B5G5R5_UNORM:
      return PIPE_FORMAT_R8G8B8A8_UNORM;
   case PIPE_FORMAT_R8_SRGB:
   case PIPE_FORMAT_R8G8_SRGB:
      return PIPE_FORMAT_R8G8B8A8_SRGB;
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
      return PIPE_FORMAT_R8G8B8A8_SNORM;
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8G8_UINT:
      return PIPE_FORMAT_R8G8B8A8_UINT;
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_SINT:
      return PIPE_FORMAT_R8G8B8A8_SINT;
   case PIPE_FORMAT_R16_UNORM: return PIPE_FORMAT_R16G16_UNORM;
   case PIPE_FORMAT_R16_SNORM: return PIPE_FORMAT_R16G16_SNORM;
   case PIPE_FORMAT_R16_UINT: return PIPE_FORMAT_R16G16_UINT;
   case PIPE_FORMAT_R16_SINT: return PIPE_FORMAT_R16G16_SINT;
   case PIPE_FORMAT_R16_FLOAT: return PIPE_FORMAT_R16G16_FLOAT;
   default:
      return f;
   }
}

static bool
fd4vk_storage_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      return true;
   default:
      return false;
   }
}

static bool
fd4vk_format_is_color_renderable(enum pipe_format format)
{
   /* R8 and R8G8 sRGB render targets are written without the sRGB encode */
   if (format == PIPE_FORMAT_R8_SRGB || format == PIPE_FORMAT_R8G8_SRGB)
      return false;
   return fd4_pipe2color(format) != RB4_NONE;
}

static bool
fd4vk_format_is_depth(enum pipe_format format)
{
   return fd4_pipe2depth(format) != (enum a4xx_depth_format)~0;
}

/* Y'CbCr formats sampled a plane per texture, the shader converting:
 * multi-planar formats with 8-, 10-, 12- or 16-bit planes, and packed 4:2:2 */
static bool
fd4vk_ycbcr_format(VkFormat vk_format)
{
   if (fd4vk_format_is_packed_422(vk_format))
      return true;
   const struct vk_format_ycbcr_info *info = vk_format_get_ycbcr_info(vk_format);
   if (!info || info->n_planes < 2)
      return false;
   for (unsigned p = 0; p < info->n_planes; p++) {
      switch (info->planes[p].format) {
      case VK_FORMAT_R8_UNORM:
      case VK_FORMAT_R8G8_UNORM:
      case VK_FORMAT_R10X6_UNORM_PACK16:
      case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
      case VK_FORMAT_R12X4_UNORM_PACK16:
      case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
      case VK_FORMAT_R16_UNORM:
      case VK_FORMAT_R16G16_UNORM:
         break;
      default:
         return false;
      }
   }
   return true;
}

static VkFormatFeatureFlags2
fd4vk_image_features(VkFormat vk_format)
{
   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const struct util_format_description *desc;
   VkFormatFeatureFlags2 f = 0;

   if (fd4vk_ycbcr_format(vk_format))
      return VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
             (vk_format_get_plane_count(vk_format) > 1
                 ? VK_FORMAT_FEATURE_2_DISJOINT_BIT : 0);

   if (format == PIPE_FORMAT_NONE)
      return 0;
   desc = util_format_description(format);

   /* No separate stencil planes, other multi-planar formats */
   if (vk_format_is_depth_or_stencil(vk_format) &&
       format != PIPE_FORMAT_Z16_UNORM &&
       format != PIPE_FORMAT_Z24_UNORM_S8_UINT &&
       format != PIPE_FORMAT_Z24X8_UNORM &&
       format != PIPE_FORMAT_Z32_FLOAT &&
       format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
      return 0;
   if (desc->layout == UTIL_FORMAT_LAYOUT_PLANAR2 ||
       desc->layout == UTIL_FORMAT_LAYOUT_PLANAR3)
      return 0;

   enum pipe_format sample_format =
      vk_format_is_depth_or_stencil(vk_format)
         ? fd4vk_pipe_format(vk_format, VK_IMAGE_ASPECT_DEPTH_BIT)
         : fd4vk_sample_format(format);

   if (fd4_pipe2tex(sample_format) != TFMT4_NONE) {
      f |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
           VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
           VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
           VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
      if (!util_format_is_pure_integer(format) &&
          !vk_format_is_depth_or_stencil(vk_format))
         f |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      if (vk_format_has_depth(vk_format))
         f |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
   }

   if (fd4vk_format_is_color_renderable(format) &&
       !util_format_is_compressed(format) &&
       !vk_format_is_depth_or_stencil(vk_format)) {
      f |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
           VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      if (!util_format_is_pure_integer(format))
         f |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   }

   if (vk_format_is_depth_or_stencil(vk_format) && fd4vk_format_is_depth(format))
      f |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;

   /* Storage images: the formats ES 3.1 and Vulkan require */
   if (fd4vk_storage_format(format))
      f |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
   if (format == PIPE_FORMAT_R32_UINT || format == PIPE_FORMAT_R32_SINT ||
       format == PIPE_FORMAT_R32_FLOAT)
      f |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
           VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   if (format == PIPE_FORMAT_R32_UINT || format == PIPE_FORMAT_R32_SINT)
      f |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;

   return f;
}

static VkFormatFeatureFlags2
fd4vk_buffer_features(VkFormat vk_format)
{
   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   VkFormatFeatureFlags2 f = 0;

   if (format == PIPE_FORMAT_NONE || vk_format_is_depth_or_stencil(vk_format) ||
       util_format_is_compressed(format))
      return 0;

   if (fd4_pipe2vtx(format) != VFMT4_NONE)
      f |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
   if (fd4_pipe2tex(format) != TFMT4_NONE)
      f |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
   if (fd4vk_storage_format(format))
      f |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT;
   if (format == PIPE_FORMAT_R32_UINT || format == PIPE_FORMAT_R32_SINT)
      f |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;

   return f;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                         VkFormat format,
                                         VkFormatProperties2 *pFormatProperties)
{
   VkFormatFeatureFlags2 image = fd4vk_image_features(format);
   VkFormatFeatureFlags2 buffer = fd4vk_buffer_features(format);

   /* Every image is linear, so both tilings are the same */
   pFormatProperties->formatProperties = (VkFormatProperties) {
      .linearTilingFeatures = (VkFormatFeatureFlags)(image & 0xffffffffu),
      .optimalTilingFeatures = (VkFormatFeatureFlags)(image & 0xffffffffu),
      .bufferFeatures = (VkFormatFeatureFlags)(buffer & 0xffffffffu),
   };

   vk_foreach_struct(ext, pFormatProperties->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3: {
         VkFormatProperties3 *p = (void *)ext;
         p->linearTilingFeatures = image;
         p->optimalTilingFeatures = image;
         p->bufferFeatures = buffer;
         break;
      }
      default:
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *info,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VkFormatFeatureFlags2 f = fd4vk_image_features(info->format);
   VkImageFormatProperties *p = &pImageFormatProperties->imageFormatProperties;

   *p = (VkImageFormatProperties) { 0 };

   if (!f)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if (info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   VkImageUsageFlags usage = info->usage;
   if ((usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
       !(f & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       !(f & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
       !(f & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
       !(f & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
              VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
       !(f & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   uint32_t max = 16384;
   switch (info->type) {
   case VK_IMAGE_TYPE_1D:
      p->maxExtent = (VkExtent3D) { max, 1, 1 };
      p->maxArrayLayers = 256;
      break;
   case VK_IMAGE_TYPE_2D:
      p->maxExtent = (VkExtent3D) { max, max, 1 };
      p->maxArrayLayers = 256;
      break;
   case VK_IMAGE_TYPE_3D:
      if (vk_format_is_depth_or_stencil(info->format))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      max = 2048;
      p->maxExtent = (VkExtent3D) { max, max, max };
      p->maxArrayLayers = 1;
      break;
   default:
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }
   p->maxMipLevels = util_logbase2(max) + 1;
   p->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   const uint32_t plane_count = vk_format_get_plane_count(info->format);
   /* textures a combined image sampler with a conversion takes */
   const uint32_t sampled_planes =
      fd4vk_format_is_packed_422(info->format) ? 2 : plane_count;
   if (sampled_planes > 1) {
      /* Y'CbCr: 2D, one level */
      if (info->type != VK_IMAGE_TYPE_2D)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      p->maxMipLevels = 1;
   }
   /* 4x MSAA in GMEM: 2D, optimal, renderable, no cube */
   if (info->type == VK_IMAGE_TYPE_2D && plane_count == 1 &&
       info->tiling == VK_IMAGE_TILING_OPTIMAL &&
       !(info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       (f & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
             VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       !(info->usage & VK_IMAGE_USAGE_STORAGE_BIT))
      p->sampleCounts |= VK_SAMPLE_COUNT_4_BIT;
   p->maxResourceSize = 1ull << 31;

   const VkPhysicalDeviceExternalImageFormatInfo *ext_info =
      vk_find_struct_const(info->pNext, PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (ext_info && ext_info->handleType ==
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      /* gralloc buffers: linear, one level, one sample */
      VkResult result = vk_android_get_ahb_image_properties(
         physicalDevice, info, pImageFormatProperties);
      if (result != VK_SUCCESS)
         return result;
      p->maxMipLevels = 1;
      p->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
      ext_info = NULL;
   }
#endif
   vk_foreach_struct(ext, pImageFormatProperties->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES:
         if (ext_info && ext_info->handleType &&
             !fd4vk_external_memory_props(
                ext_info->handleType,
                &((VkExternalImageFormatProperties *)ext)->externalMemoryProperties))
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
         break;
      case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES:
         ((VkSamplerYcbcrConversionImageFormatProperties *)ext)
            ->combinedImageSamplerDescriptorCount = sampled_planes;
         break;
      default:
         break;
      }
   }

   return VK_SUCCESS;
}

/* Images */

static void
fd4vk_plane_layout(struct fd4vk_image *image, struct fdl_layout *l,
                   VkFormat vk_format, uint32_t width, uint32_t height)
{
   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   uint32_t depth = image->vk.extent.depth;
   uint32_t layers_in_level, alignment, size = 0;

   memset(l, 0, sizeof(*l));
   if (image->vk.samples > 1 && !vk_format_is_depth_or_stencil(image->vk.format))
      format = fd4vk_ms_format(format);
   /* Multisampled D16 is kept as Z24X8: GMEM stores of 16-bit samples hang
    * with 4x colour attachments in the pass */
   if (image->vk.samples > 1 && format == PIPE_FORMAT_Z16_UNORM)
      format = PIPE_FORMAT_Z24X8_UNORM;
   l->format = format;
   l->width0 = width;
   l->height0 = height;
   l->depth0 = depth;
   /* Multisampled: the samples of a pixel side by side, as GMEM stores
    * them (freedreno: layout cpp *= nr_samples) */
   l->cpp = util_format_get_blocksize(format) * image->vk.samples;
   l->cpp_shift = ffs(util_next_power_of_two(l->cpp)) - 1;
   l->mip_levels = image->vk.mip_levels;
   l->nr_samples = image->vk.samples;

   if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
      l->layer_first = false;
      layers_in_level = image->vk.array_layers;
      alignment = 4096;
   } else {
      l->layer_first = true;
      layers_in_level = 1;
      alignment = 1;
   }

   /* 32 pixel alignment */
   fdl_set_pitchalign(l, fdl_cpp_shift(l) + 5);

   for (uint32_t level = 0; level < image->vk.mip_levels; level++) {
      struct fdl_slice *slice = &l->slices[level];
      uint32_t pitch = fdl_pitch(l, level);
      /* An even number of rows: multisampled GMEM stores and resolves
       * write rows in pairs */
      uint32_t nblocksy = align(util_format_get_nblocksy(format, height), 2);

      slice->offset = size;
      if (image->vk.image_type == VK_IMAGE_TYPE_3D && level > 1 &&
          l->slices[level - 1].size0 <= 0xf000)
         slice->size0 = l->slices[level - 1].size0;
      else
         slice->size0 = align(nblocksy * pitch, alignment);

      size += slice->size0 * depth * layers_in_level;

      width = u_minify(width, 1);
      height = u_minify(height, 1);
      depth = u_minify(depth, 1);
   }

   if (l->layer_first) {
      l->layer_size = align(size, 4096);
      size = l->layer_size * image->vk.array_layers;
   }
   l->size = size;
}

/* Every plane in one memory binding, each on a page of its own */
static void
fd4vk_image_layout(struct fd4vk_image *image)
{
   const VkFormat format = image->vk.format;

   const bool sep_stencil = format == VK_FORMAT_D32_SFLOAT_S8_UINT;

   image->plane_count = sep_stencil ? 2 : vk_format_get_plane_count(format);
   image->size = 0;
   for (uint32_t p = 0; p < image->plane_count; p++) {
      struct fdl_layout *l = p ? &image->plane_layout[p - 1] : &image->layout;
      VkFormat plane_format =
         sep_stencil ? (p ? VK_FORMAT_S8_UINT : VK_FORMAT_D32_SFLOAT)
         : image->plane_count > 1 ? vk_format_get_plane_format(format, p) : format;
      fd4vk_plane_layout(image, l, plane_format,
                         vk_format_get_plane_width(format, p, image->vk.extent.width),
                         vk_format_get_plane_height(format, p, image->vk.extent.height));
      /* Disjoint planes each start their own binding */
      image->plane_offset[p] =
         (image->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT) ? 0 : image->size;
      image->size = align64(image->size + l->size, 4096);
   }
}

/* A gralloc buffer's layout: linear, at its pitch, planes where the buffer
 * has them */
static VkResult
fd4vk_image_set_gralloc_layout(struct fd4vk_image *image,
                               const VkImageDrmFormatModifierExplicitCreateInfoEXT *eci)
{
   if (eci->drmFormatModifier != DRM_FORMAT_MOD_LINEAR ||
       eci->drmFormatModifierPlaneCount != image->plane_count)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   image->size = 0;
   for (uint32_t p = 0; p < image->plane_count; p++) {
      const VkSubresourceLayout *plane = &eci->pPlaneLayouts[p];
      struct fdl_layout *l = p ? &image->plane_layout[p - 1] : &image->layout;
      uint32_t height = vk_format_get_plane_height(image->vk.format, p,
                                                   image->vk.extent.height);
      l->pitch0 = plane->rowPitch;
      /* 32-byte aligned, as the RB pitch fields need */
      l->pitchalign = 5;
      l->slices[0].offset = 0;
      l->slices[0].size0 =
         plane->rowPitch * util_format_get_nblocksy(l->format, height);
      l->size = l->slices[0].size0;
      l->layer_size = align64(l->size, 4096);
      image->plane_offset[p] = plane->offset;
      image->size = MAX2(image->size, plane->offset + l->size);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct fd4vk_image *image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));

   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   fd4vk_image_layout(image);

   /* Gralloc buffers: their pitch, then their memory */
   if (vk_image_is_android_native_buffer(&image->vk)) {
      VkImageDrmFormatModifierExplicitCreateInfoEXT eci;
      VkSubresourceLayout planes[1];
      VkResult result = vk_android_get_anb_layout(pCreateInfo, &eci, planes, 1);
      if (result == VK_SUCCESS)
         result = fd4vk_image_set_gralloc_layout(image, &eci);
      if (result == VK_SUCCESS)
         result = vk_android_import_anb(&device->vk, pCreateInfo, pAllocator,
                                        &image->vk);
      if (result != VK_SUCCESS) {
         vk_image_destroy(&device->vk, pAllocator, &image->vk);
         return vk_error(device, result);
      }
   }

   *pImage = fd4vk_image_to_handle(image);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyImage(VkDevice _device, VkImage _image,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_image, image, _image);

   if (image)
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetImageMemoryRequirements2(VkDevice _device,
                                  const VkImageMemoryRequirementsInfo2 *pInfo,
                                  VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(fd4vk_image, image, pInfo->image);
   uint64_t size = image->size;

   const VkImagePlaneMemoryRequirementsInfo *plane_info =
      vk_find_struct_const(pInfo->pNext, IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);
   if (plane_info && (image->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT))
      size = fd4vk_image_plane_layout(
         image, fd4vk_aspect_plane(plane_info->planeAspect))->size;

   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = align64(size, 4096),
      .alignment = 4096,
      .memoryTypeBits = 1,
   };

   vk_foreach_struct(ext, pMemoryRequirements->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *req = (void *)ext;
         bool gralloc = vk_image_is_android_native_buffer(&image->vk) ||
                        vk_image_is_android_hardware_buffer(&image->vk);
         req->prefersDedicatedAllocation = gralloc;
         req->requiresDedicatedAllocation = gralloc;
         break;
      }
      default:
         break;
      }
   }
}

/* maintenance4: the requirements of an image not created yet, from a
 * temporary one */
VKAPI_ATTR void VKAPI_CALL
fd4vk_GetDeviceImageMemoryRequirements(VkDevice _device,
                                       const VkDeviceImageMemoryRequirements *pInfo,
                                       VkMemoryRequirements2 *pMemoryRequirements)
{
   VkImage image;
   if (fd4vk_CreateImage(_device, pInfo->pCreateInfo, NULL, &image) != VK_SUCCESS) {
      pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) { 0 };
      return;
   }
   const VkImagePlaneMemoryRequirementsInfo plane = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
      .planeAspect = pInfo->planeAspect,
   };
   const VkImageMemoryRequirementsInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
      .pNext = (pInfo->pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT) ? &plane : NULL,
      .image = image,
   };
   fd4vk_GetImageMemoryRequirements2(_device, &info, pMemoryRequirements);
   fd4vk_DestroyImage(_device, image, NULL);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetDeviceImageSparseMemoryRequirements(
   VkDevice device, const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pCount, VkSparseImageMemoryRequirements2 *pReqs)
{
   *pCount = 0;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetImageSparseMemoryRequirements2(
   VkDevice device, const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pCount, VkSparseImageMemoryRequirements2 *pReqs)
{
   *pCount = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_BindImageMemory2(VkDevice _device, uint32_t count,
                       const VkBindImageMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(fd4vk_image, image, pBindInfos[i].image);
      VK_FROM_HANDLE(fd4vk_device_memory, mem, pBindInfos[i].memory);

#ifdef VK_USE_PLATFORM_ANDROID_KHR
      /* Swapchain images with deferred allocation get their gralloc buffer
       * here, with no memory: import it as at creation */
      if (!mem && vk_find_struct_const(pBindInfos[i].pNext, NATIVE_BUFFER_ANDROID)) {
         VK_FROM_HANDLE(fd4vk_device, device, _device);
         const VkImageCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = pBindInfos[i].pNext,
         };
         VkImageDrmFormatModifierExplicitCreateInfoEXT eci;
         VkSubresourceLayout planes[1];
         image->vk.android_buffer_type = ANDROID_BUFFER_NATIVE;
         VkResult result = vk_android_get_anb_layout(&ci, &eci, planes, 1);
         if (result == VK_SUCCESS)
            result = fd4vk_image_set_gralloc_layout(image, &eci);
         if (result == VK_SUCCESS)
            result = vk_android_import_anb(&device->vk, &ci, NULL, &image->vk);
         const VkBindMemoryStatus *status =
            vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
         if (status && status->pResult)
            *status->pResult = result;
         if (result != VK_SUCCESS)
            return vk_error(image, result);
         continue;
      }
#endif

#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
      /* AHB images get their layout from the buffer they are bound to */
      if (vk_image_is_android_hardware_buffer(&image->vk)) {
         VkImageDrmFormatModifierExplicitCreateInfoEXT eci;
         VkSubresourceLayout planes[3];
         VkResult result = mem->vk.ahardware_buffer
            ? vk_android_get_ahb_layout(mem->vk.ahardware_buffer, &eci, planes, 3)
            : VK_ERROR_INVALID_EXTERNAL_HANDLE;
         if (result == VK_SUCCESS)
            result = fd4vk_image_set_gralloc_layout(image, &eci);
         if (result != VK_SUCCESS) {
            const VkBindMemoryStatus *status =
               vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
            if (status && status->pResult)
               *status->pResult = result;
            return vk_error(image, result);
         }
      }
#endif

      const VkBindImagePlaneMemoryInfo *plane_info =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
      if (plane_info && (image->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT)) {
         uint32_t p = fd4vk_aspect_plane(plane_info->planeAspect);
         image->plane_mem[p] = mem;
         image->plane_mem_offset[p] = pBindInfos[i].memoryOffset;
      } else {
         for (uint32_t p = 0; p < ARRAY_SIZE(image->plane_mem); p++) {
            image->plane_mem[p] = mem;
            image->plane_mem_offset[p] = pBindInfos[i].memoryOffset;
         }
      }
      image->mem = image->plane_mem[0];
      image->offset = image->plane_mem_offset[0];

      const VkBindMemoryStatus *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
      if (status && status->pResult)
         *status->pResult = VK_SUCCESS;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetImageSubresourceLayout2KHR(VkDevice _device, VkImage _image,
                                    const VkImageSubresource2KHR *pSubresource,
                                    VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(fd4vk_image, image, _image);
   const VkImageSubresource *sub = &pSubresource->imageSubresource;
   uint32_t plane = fd4vk_image_aspect_plane(image, sub->aspectMask);
   const struct fdl_layout *l = fd4vk_image_plane_layout(image, plane);
   uint32_t level = sub->mipLevel;

   pLayout->subresourceLayout = (VkSubresourceLayout) {
      .offset = image->plane_offset[plane] +
                fdl_surface_offset(l, level, sub->arrayLayer),
      .size = l->slices[level].size0 *
              (image->vk.image_type == VK_IMAGE_TYPE_3D
                  ? u_minify(image->vk.extent.depth, level)
                  : 1),
      .rowPitch = fdl_pitch(l, level),
      .arrayPitch = fdl_layer_stride(l, level),
      .depthPitch = l->slices[level].size0,
   };
}

uint64_t
fd4vk_image_plane_offset(const struct fd4vk_image *image, uint32_t plane,
                         uint32_t level, uint32_t layer)
{
   return image->plane_mem_offset[plane] + image->plane_offset[plane] +
          fdl_surface_offset(fd4vk_image_plane_layout(image, plane), level,
                             layer);
}

uint64_t
fd4vk_image_offset(const struct fd4vk_image *image, uint32_t level,
                   uint32_t layer)
{
   return fd4vk_image_plane_offset(image, 0, level, layer);
}

/* Image views */

static enum a4xx_tex_type
tex_type(VkImageViewType type)
{
   switch (type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
   case VK_IMAGE_VIEW_TYPE_2D:
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      return A4XX_TEX_2D;
   case VK_IMAGE_VIEW_TYPE_3D:
      return A4XX_TEX_3D;
   case VK_IMAGE_VIEW_TYPE_CUBE:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return A4XX_TEX_CUBE;
   default:
      return A4XX_TEX_2D;
   }
}

static unsigned
pipe_swizzle(VkComponentSwizzle s)
{
   switch (s) {
   case VK_COMPONENT_SWIZZLE_R: return PIPE_SWIZZLE_X;
   case VK_COMPONENT_SWIZZLE_G: return PIPE_SWIZZLE_Y;
   case VK_COMPONENT_SWIZZLE_B: return PIPE_SWIZZLE_Z;
   case VK_COMPONENT_SWIZZLE_A: return PIPE_SWIZZLE_W;
   case VK_COMPONENT_SWIZZLE_ZERO: return PIPE_SWIZZLE_0;
   case VK_COMPONENT_SWIZZLE_ONE: return PIPE_SWIZZLE_1;
   default: return PIPE_SWIZZLE_X;
   }
}

/* The ir3 sampler swizzle key entry for this view, as
 * fd4_set_sampler_views(): integer formats need the shader to fix up */
static uint16_t
sampler_swizzle_key(enum pipe_format format, uint32_t texconst0)
{
   uint16_t key = (texconst0 & 0xfff0) >> 4;
   const struct util_format_description *desc = util_format_description(format);
   int c = util_format_get_first_non_void_channel(desc->format);

   if (c >= 0 && desc->channel[c].pure_integer) {
      switch (desc->channel[c].size) {
      case 8: key |= 0x1000; break;
      case 16: key |= 0x2000; break;
      case 32: key |= 0x3000; break;
      case 10: key |= 0x4000; break;
      default: break;
      }
   }
   return key;
}

static void
view_init_plane(struct fd4vk_image_view *view, struct fd4vk_image *image,
                uint32_t plane, VkImageViewType view_type, VkFormat vk_format,
                VkImageAspectFlags aspects, uint32_t base_level,
                uint32_t levels, uint32_t base_layer, uint32_t layers,
                const VkComponentMapping *swizzle)
{
   /* The stencil aspect of D24S8 (the runtime's view format is S8_UINT, a
    * byte per texel) is the top byte of each 32-bit texel */
   enum pipe_format format =
      image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT &&
            aspects == VK_IMAGE_ASPECT_STENCIL_BIT
         ? fd4vk_pipe_format(image->vk.format, aspects)
         : fd4vk_pipe_format(vk_format, aspects);
   /* Multisampled D16 is kept as Z24X8 (see the layouts) */
   if (format == PIPE_FORMAT_Z16_UNORM && image->layout.format == PIPE_FORMAT_Z24X8_UNORM)
      format = PIPE_FORMAT_Z24X8_UNORM;
   const struct fdl_layout *l = fd4vk_image_plane_layout(image, plane);
   const uint32_t width0 =
      vk_format_get_plane_width(image->vk.format, plane, image->vk.extent.width);
   const uint32_t height0 =
      vk_format_get_plane_height(image->vk.format, plane, image->vk.extent.height);
   enum pipe_format ms_orig = PIPE_FORMAT_NONE;
   /* Depth/stencil images keep their format when multisampled: so do their
    * raw views (the D16 resolve reads one as R16_UINT) */
   if (image->vk.samples > 1 && !vk_format_is_depth_or_stencil(image->vk.format) &&
       fd4vk_ms_format(format) != format) {
      ms_orig = format;
      format = fd4vk_ms_format(format);
   }
   uint32_t lvl = base_level;

   view->image = image;
   view->format = format;
   view->base_level = base_level;
   view->base_layer = base_layer;
   view->layers = layers;
   view->offset = fd4vk_image_plane_offset(image, plane, lvl, base_layer);
   view->bo = image->plane_mem[plane] ? image->plane_mem[plane]->bo : NULL;
   view->layout_plane = plane;
   view->plane_count = 1;

   enum pipe_format tex_format = fd4vk_sample_format(format);
   /* IDENTITY (internal views pass a zeroed mapping) is the channel itself */
   unsigned sw[4] = {
      swizzle->r ? pipe_swizzle(swizzle->r) : PIPE_SWIZZLE_X,
      swizzle->g ? pipe_swizzle(swizzle->g) : PIPE_SWIZZLE_Y,
      swizzle->b ? pipe_swizzle(swizzle->b) : PIPE_SWIZZLE_Z,
      swizzle->a ? pipe_swizzle(swizzle->a) : PIPE_SWIZZLE_W,
   };
   if (ms_orig != PIPE_FORMAT_NONE) {
      /* channels the original format lacks read as 0 (alpha 1) */
      const struct util_format_description *d = util_format_description(ms_orig);
      for (unsigned i = 0; i < 4; i++) {
         if (sw[i] <= PIPE_SWIZZLE_W && d->swizzle[sw[i]] == PIPE_SWIZZLE_0)
            sw[i] = sw[i] == PIPE_SWIZZLE_W ? PIPE_SWIZZLE_1 : PIPE_SWIZZLE_0;
         else if (sw[i] <= PIPE_SWIZZLE_W && d->swizzle[sw[i]] == PIPE_SWIZZLE_1)
            sw[i] = PIPE_SWIZZLE_1;
      }
   }
   if (util_format_is_depth_or_stencil(format)) {
      /* Depth or stencil reads as (D or S, 0, 0, 1); the formats describe
       * no other channels, which would otherwise read the first */
      for (unsigned i = 0; i < 4; i++) {
         if (sw[i] == PIPE_SWIZZLE_Y || sw[i] == PIPE_SWIZZLE_Z)
            sw[i] = PIPE_SWIZZLE_0;
         else if (sw[i] == PIPE_SWIZZLE_W)
            sw[i] = PIPE_SWIZZLE_1;
      }
   }
   if (format == PIPE_FORMAT_A4R4G4B4_UNORM) {
      /* VK B4G4R4A4 read through the B4G4R4A4 (pipe order) decoder */
      static const unsigned pre[4] = { PIPE_SWIZZLE_Y, PIPE_SWIZZLE_X,
                                       PIPE_SWIZZLE_W, PIPE_SWIZZLE_Z };
      for (unsigned i = 0; i < 4; i++)
         if (sw[i] <= PIPE_SWIZZLE_W)
            sw[i] = pre[sw[i]];
   }
   uint32_t swiz = fd4_tex_swiz(tex_format, sw[0], sw[1], sw[2], sw[3]);

   view->tex[0] = A4XX_TEX_CONST_0_TYPE(tex_type(view_type)) |
                  A4XX_TEX_CONST_0_FMT(fd4_pipe2tex(tex_format)) |
                  A4XX_TEX_CONST_0_MIPLVLS(levels - 1) | swiz |
                  COND(util_format_is_srgb(format), A4XX_TEX_CONST_0_SRGB);
   /* multisampled: 4x as wide, a texel per sample */
   view->tex[1] = A4XX_TEX_CONST_1_WIDTH(u_minify(width0, lvl) *
                                         image->vk.samples) |
                  A4XX_TEX_CONST_1_HEIGHT(u_minify(height0, lvl));
   view->tex[2] = A4XX_TEX_CONST_2_PITCHALIGN(l->pitchalign - 5) |
                  A4XX_TEX_CONST_2_PITCH(fdl_pitch(l, lvl));
   if (format == PIPE_FORMAT_X24S8_UINT)
      view->tex[2] |= A4XX_TEX_CONST_2_SWAP(XYZW);
   view->tex[3] = 0;
   view->tex4 = 0;

   switch (view_type) {
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      view->tex[3] = A4XX_TEX_CONST_3_DEPTH(layers) |
                     A4XX_TEX_CONST_3_LAYERSZ(l->layer_size);
      break;
   case VK_IMAGE_VIEW_TYPE_CUBE:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      view->tex[3] = A4XX_TEX_CONST_3_DEPTH(layers / 6) |
                     A4XX_TEX_CONST_3_LAYERSZ(l->layer_size);
      break;
   case VK_IMAGE_VIEW_TYPE_3D:
      view->tex[3] =
         A4XX_TEX_CONST_3_DEPTH(u_minify(image->vk.extent.depth, lvl)) |
         A4XX_TEX_CONST_3_LAYERSZ(l->slices[lvl].size0);
      view->tex4 = A4XX_TEX_CONST_4_LAYERSZ(
         l->slices[image->vk.mip_levels - 1].size0);
      break;
   default:
      break;
   }

   view->swizzle_key = sampler_swizzle_key(format, view->tex[0]);
   view->astc_srgb = (view->tex[0] & A4XX_TEX_CONST_0_SRGB) &&
                     util_format_description(format)->layout ==
                        UTIL_FORMAT_LAYOUT_ASTC;

   /* Storage image state, as translate_image() */
   view->storage.cpp = l->cpp;
   view->storage.pitch = fdl_pitch(l, lvl);
   view->storage.width = u_minify(width0, lvl);
   view->storage.height = u_minify(height0, lvl);
   view->storage.fmt = fd4_pipe2color(format);
   view->storage.pitchalign = l->pitchalign - 5;
   view->storage.type = tex_type(view_type) == A4XX_TEX_CUBE
                           ? A4XX_TEX_2D : tex_type(view_type);
   if (view_type == VK_IMAGE_VIEW_TYPE_3D) {
      view->storage.array_pitch = l->slices[lvl].size0;
      view->storage.depth = u_minify(image->vk.extent.depth, lvl);
      view->storage.tex4 = A4XX_TEX_CONST_4_LAYERSZ(view->storage.array_pitch);
   } else {
      view->storage.array_pitch = l->layer_size;
      view->storage.depth = layers;
   }
}

void
fd4vk_image_view_init(struct fd4vk_image_view *view, struct fd4vk_image *image,
                      VkImageViewType view_type, VkFormat vk_format,
                      VkImageAspectFlags aspects, uint32_t base_level,
                      uint32_t levels, uint32_t base_layer, uint32_t layers,
                      const VkComponentMapping *swizzle)
{
   const VkImageAspectFlags planes = aspects & (VK_IMAGE_ASPECT_PLANE_0_BIT |
                                                VK_IMAGE_ASPECT_PLANE_1_BIT |
                                                VK_IMAGE_ASPECT_PLANE_2_BIT);

   /* Packed 4:2:2: luma from an R8G8 view (Y in R for G8B8G8R8, in G for
    * B8G8R8G8), chroma from an R8G8B8A8 view of half the width with Cb, Cr
    * swizzled to R, G as a 2-plane 4:2:2 chroma plane has them; the sampler's
    * conversion is the 2-plane format's */
   if (fd4vk_format_is_packed_422(image->vk.format)) {
      const bool gbgr = image->vk.format == VK_FORMAT_G8B8G8R8_422_UNORM;
      const VkComponentMapping luma = {
         gbgr ? VK_COMPONENT_SWIZZLE_R : VK_COMPONENT_SWIZZLE_G,
         VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO,
         VK_COMPONENT_SWIZZLE_ONE,
      };
      const VkComponentMapping chroma = {
         gbgr ? VK_COMPONENT_SWIZZLE_G : VK_COMPONENT_SWIZZLE_R,
         gbgr ? VK_COMPONENT_SWIZZLE_A : VK_COMPONENT_SWIZZLE_B,
         VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE,
      };
      struct fd4vk_image_view pv;
      view_init_plane(view, image, 0, view_type, VK_FORMAT_R8G8_UNORM,
                      VK_IMAGE_ASPECT_COLOR_BIT, base_level, levels,
                      base_layer, layers, &luma);
      view_init_plane(&pv, image, 0, view_type, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_ASPECT_COLOR_BIT, base_level, levels,
                      base_layer, layers, &chroma);
      pv.tex[1] = (pv.tex[1] & ~A4XX_TEX_CONST_1_WIDTH__MASK) |
                  A4XX_TEX_CONST_1_WIDTH(
                     DIV_ROUND_UP(u_minify(image->vk.extent.width, base_level), 2));
      memcpy(view->plane[0].tex, pv.tex, sizeof(pv.tex));
      view->plane[0].tex4 = pv.tex4;
      view->plane[0].offset = pv.offset;
      view->plane[0].bo = pv.bo;
      view->plane_count = 2;
      return;
   }

   /* One plane (single-plane formats, or views of one plane) */
   if (image->plane_count == 1 || util_bitcount(planes) <= 1) {
      view_init_plane(view, image, fd4vk_image_aspect_plane(image, aspects),
                      view_type,
                      vk_format, aspects, base_level, levels, base_layer,
                      layers, swizzle);
      return;
   }

   /* Every plane, for a Y'CbCr conversion: the sampler's conversion does
    * the swizzle */
   const VkComponentMapping identity = { 0 };
   view_init_plane(view, image, 0, view_type,
                   vk_format_get_plane_format(image->vk.format, 0),
                   VK_IMAGE_ASPECT_PLANE_0_BIT, base_level, levels, base_layer,
                   layers, &identity);
   for (uint32_t p = 1; p < image->plane_count; p++) {
      struct fd4vk_image_view pv;
      view_init_plane(&pv, image, p, view_type,
                      vk_format_get_plane_format(image->vk.format, p),
                      VK_IMAGE_ASPECT_PLANE_0_BIT << p, base_level, levels,
                      base_layer, layers, &identity);
      memcpy(view->plane[p - 1].tex, pv.tex, sizeof(pv.tex));
      view->plane[p - 1].tex4 = pv.tex4;
      view->plane[p - 1].offset = pv.offset;
      view->plane[p - 1].bo = pv.bo;
   }
   view->plane_count = image->plane_count;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateImageView(VkDevice _device,
                      const VkImageViewCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkImageView *pView)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_image, image, pCreateInfo->image);
   struct fd4vk_image_view *view =
      vk_image_view_create(&device->vk, pCreateInfo, pAllocator, sizeof(*view));

   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkComponentMapping swizzle = {
      view->vk.swizzle.r, view->vk.swizzle.g, view->vk.swizzle.b,
      view->vk.swizzle.a,
   };
   fd4vk_image_view_init(view, image, view->vk.view_type, view->vk.view_format,
                         view->vk.aspects, view->vk.base_mip_level,
                         view->vk.level_count, view->vk.base_array_layer,
                         view->vk.layer_count, &swizzle);

   *pView = fd4vk_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyImageView(VkDevice _device, VkImageView _view,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_image_view, view, _view);

   if (view)
      vk_image_view_destroy(&device->vk, pAllocator, &view->vk);
}

/* Texel buffer views */

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateBufferView(VkDevice _device,
                       const VkBufferViewCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkBufferView *pView)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, pCreateInfo->buffer);
   struct fd4vk_buffer_view *view =
      vk_buffer_view_create(&device->vk, pCreateInfo, pAllocator, sizeof(*view));

   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   enum pipe_format format = vk_format_to_pipe_format(view->vk.format);
   uint32_t elements = view->vk.elements;

   view->bo = buffer->mem->bo;
   view->offset = buffer->offset + view->vk.offset;
   view->tex[0] = A4XX_TEX_CONST_0_TYPE(A4XX_TEX_2D) |
                  A4XX_TEX_CONST_0_FMT(fd4_pipe2tex(format)) |
                  fd4_tex_swiz(format, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y,
                               PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W);
   view->tex[1] = A4XX_TEX_CONST_1_WIDTH(elements & BITFIELD_MASK(15)) |
                  A4XX_TEX_CONST_1_HEIGHT(elements >> 15);
   view->tex[2] = A4XX_TEX_CONST_2_BUFFER;
   view->tex[3] = 0;
   view->swizzle_key = sampler_swizzle_key(format, view->tex[0]);

   view->storage.cpp = util_format_get_blocksize(format);
   view->storage.fmt = fd4_pipe2color(format);
   view->storage.width = elements & BITFIELD_MASK(16);
   view->storage.height = elements >> 16;
   view->storage.type = A4XX_TEX_2D;
   view->storage.buffer = true;

   *pView = fd4vk_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyBufferView(VkDevice _device, VkBufferView _view,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_buffer_view, view, _view);

   if (view)
      vk_buffer_view_destroy(&device->vk, pAllocator, &view->vk);
}

/* Samplers */

static enum a4xx_tex_clamp
tex_clamp(VkSamplerAddressMode mode, bool *needs_border)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return A4XX_TEX_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return A4XX_TEX_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      *needs_border = true;
      return A4XX_TEX_CLAMP_TO_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return A4XX_TEX_MIRROR_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return A4XX_TEX_MIRROR_CLAMP;
   default:
      return A4XX_TEX_REPEAT;
   }
}

static enum a4xx_tex_filter
tex_filter(VkFilter filter, bool aniso)
{
   return filter == VK_FILTER_LINEAR
             ? (aniso ? A4XX_TEX_ANISO : A4XX_TEX_LINEAR)
             : A4XX_TEX_NEAREST;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateSampler(VkDevice _device, const VkSamplerCreateInfo *ci,
                    const VkAllocationCallbacks *pAllocator,
                    VkSampler *pSampler)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct fd4vk_sampler *sampler =
      vk_sampler_create(&device->vk, ci, pAllocator, sizeof(*sampler));

   if (!sampler)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   unsigned aniso = ci->anisotropyEnable
      ? util_last_bit(MIN2((unsigned)ci->maxAnisotropy >> 1, 8))
      : 0;
   bool miplinear = ci->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
   bool needs_border = false;

   sampler->samp[0] =
      COND(miplinear, A4XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) |
      A4XX_TEX_SAMP_0_XY_MAG(tex_filter(ci->magFilter, aniso)) |
      A4XX_TEX_SAMP_0_XY_MIN(tex_filter(ci->minFilter, aniso)) |
      A4XX_TEX_SAMP_0_ANISO(aniso) |
      A4XX_TEX_SAMP_0_LOD_BIAS(CLAMP(ci->mipLodBias, -16.0f, 15.99f)) |
      A4XX_TEX_SAMP_0_WRAP_S(tex_clamp(ci->addressModeU, &needs_border)) |
      A4XX_TEX_SAMP_0_WRAP_T(tex_clamp(ci->addressModeV, &needs_border)) |
      A4XX_TEX_SAMP_0_WRAP_R(tex_clamp(ci->addressModeW, &needs_border));

   sampler->samp[1] =
      COND(ci->unnormalizedCoordinates, A4XX_TEX_SAMP_1_UNNORM_COORDS) |
      A4XX_TEX_SAMP_1_MIN_LOD(CLAMP(ci->minLod, 0.0f, 15.0f)) |
      A4XX_TEX_SAMP_1_MAX_LOD(CLAMP(ci->maxLod, 0.0f, 15.0f));
   if (ci->compareEnable)
      sampler->samp[1] |= A4XX_TEX_SAMP_1_COMPARE_FUNC(ci->compareOp);

   sampler->needs_border = needs_border;

   /* Packed 4:2:2 is sampled as the 2-plane 4:2:2 format (see the views) */
   sampler->ycbcr = NULL;
   if (sampler->vk.ycbcr_conversion) {
      sampler->ycbcr_state = sampler->vk.ycbcr_conversion->state;
      if (fd4vk_format_is_packed_422(sampler->ycbcr_state.format)) {
         /* as vk_create_ycbcr_conversion() decides for a subsampled format */
         sampler->ycbcr_state.format = VK_FORMAT_G8_B8R8_2PLANE_422_UNORM;
         sampler->ycbcr_state.chroma_reconstruction =
            sampler->ycbcr_state.chroma_offsets[0] == VK_CHROMA_LOCATION_COSITED_EVEN ||
            sampler->ycbcr_state.chroma_offsets[1] == VK_CHROMA_LOCATION_COSITED_EVEN;
      }
      sampler->ycbcr = &sampler->ycbcr_state;
   }

   /* The border entry, as fd_setup_border_colors(): fp16 and fp32 for float
    * formats, int16 and int32 for integer formats */
   VkClearColorValue border = sampler->vk.border_color_value;
   uint16_t *bcolor = (uint16_t *)sampler->border;
   uint32_t *bcolor32 = (uint32_t *)&bcolor[16];
   memset(sampler->border, 0, sizeof(sampler->border));
   for (unsigned j = 0; j < 4; j++) {
      if (vk_border_color_is_int(sampler->vk.border_color)) {
         bcolor32[j + 4] = border.int32[j];
         bcolor[j + 8] = border.int32[j];
      } else {
         bcolor32[j] = fui(border.float32[j]);
         bcolor[j] = _mesa_float_to_half(border.float32[j]);
      }
   }

   *pSampler = fd4vk_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroySampler(VkDevice _device, VkSampler _sampler,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_sampler, sampler, _sampler);

   if (sampler)
      vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
}

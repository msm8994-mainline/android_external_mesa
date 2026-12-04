/*
 * Copyright © 2026 davigamer987
 * SPDX-License-Identifier: MIT
 *
 * Vulkan driver for Adreno 4xx (A405/A420/A430): private definitions.
 */

#ifndef FD4VK_PRIVATE_H
#define FD4VK_PRIVATE_H

#include "vk_alloc.h"
#include "vk_buffer.h"
#include "vk_buffer_view.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_sampler.h"
#include "vk_sync.h"
#include "vk_util.h"

#include "util/list.h"
#include "util/simple_mtx.h"

#include "drm/freedreno_drmif.h"
#include "drm/freedreno_ringbuffer.h"
#include "common/freedreno_dev_info.h"
#include "fdl/freedreno_layout.h"

#include "fd4vk_entrypoints.h"

#define FD4VK_API_VERSION VK_MAKE_VERSION(1, 0, VK_HEADER_VERSION)

/* Size of each command stream chunk of a command buffer */
#define FD4VK_CS_CHUNK (16 * 1024)

/* maxPushConstantsSize, in bytes */
#define FD4VK_MAX_PUSH_CONSTANTS 128

struct ir3_compiler;
struct fd4vk_pipeline;
struct fd4vk_descriptor_set;

struct fd4vk_instance {
   struct vk_instance vk;
};

struct fd4vk_physical_device {
   struct vk_physical_device vk;

   int fd;
   struct fd_device *dev;
   struct fd_dev_id dev_id;
   uint64_t gmem_size;
   uint64_t heap_size;

   struct ir3_compiler *compiler;

   struct vk_sync_type syncobj_type;
   const struct vk_sync_type *sync_types[2];
};

struct fd4vk_queue {
   struct vk_queue vk;
   struct fd_pipe *pipe;
   /* Fence of the last submit with work, or -1; submits are in order, so
    * work-less submits signal with it */
   int last_fence_fd;
};

struct fd4vk_device {
   struct vk_device vk;
   struct fd4vk_physical_device *pdev;
   struct fd_device *dev;
   struct fd4vk_queue queue;

   /* Internal compute pipelines for transfer commands, made on first use */
   simple_mtx_t meta_lock;
   VkDescriptorSetLayout meta_set_layout;
   VkPipelineLayout meta_layout;
   VkPipeline copy_pipeline;
   VkPipeline fill_pipeline;
};

struct fd4vk_device_memory {
   struct vk_device_memory vk;
   struct fd_bo *bo;
   void *map;
};

struct fd4vk_buffer {
   struct vk_buffer vk;
   struct fd4vk_device_memory *mem;
   VkDeviceSize offset;
};

struct fd4vk_image {
   struct vk_image vk;
   struct fdl_layout layout;
   struct fd4vk_device_memory *mem;
   uint64_t offset;
};

/* State for the storage image (SSBO) slot, as struct fd4_image */
struct fd4vk_storage_state {
   uint32_t cpp, pitch, array_pitch;
   uint32_t width, height, depth;
   uint32_t fmt;  /* a4xx_color_fmt */
   uint32_t type; /* a4xx_tex_type, cube as 2D */
   uint32_t pitchalign;
   uint32_t tex4;
   bool buffer;
};

struct fd4vk_image_view {
   struct vk_image_view vk;
   struct fd4vk_image *image;
   enum pipe_format format;
   uint32_t base_level, base_layer, layers;
   uint64_t offset; /* from the start of the memory object */
   uint32_t tex[4]; /* TEX_CONST_0..3 */
   uint32_t tex4;   /* or-ed into the address dword */
   uint16_t swizzle_key;
   struct fd4vk_storage_state storage;
};

struct fd4vk_buffer_view {
   struct vk_buffer_view vk;
   struct fd_bo *bo;
   uint64_t offset;
   uint32_t tex[4];
   uint16_t swizzle_key;
   struct fd4vk_storage_state storage;
};

#define FD4VK_BORDER_SIZE 0x40

struct fd4vk_sampler {
   struct vk_sampler vk;
   uint32_t samp[2];
   bool needs_border;
   uint8_t border[FD4VK_BORDER_SIZE];
};

/* One chunk of a command buffer's command stream */
struct fd4vk_cs_chunk {
   struct list_head link;
   struct fd_ringbuffer *ring;
};

/* A buffer object of a command buffer's upload space */
struct fd4vk_upload_bo {
   struct list_head link;
   struct fd_bo *bo;
};

struct fd4vk_cmd_buffer {
   struct vk_command_buffer vk;
   struct fd4vk_device *device;
   struct list_head chunks; /* fd4vk_cs_chunk */
   struct fd_ringbuffer *ring; /* the last chunk's ring */

   /* Data the GPU reads while executing, e.g. border colors */
   struct list_head upload_bos; /* fd4vk_upload_bo */
   struct fd_bo *upload_bo;
   uint8_t *upload_map;
   uint32_t upload_offset, upload_size;
   bool restored; /* A4xx default state emitted */

   struct {
      struct fd4vk_pipeline *pipeline;
      struct fd4vk_descriptor_set *sets[MESA_VK_MAX_DESCRIPTOR_SETS];
      uint32_t dyn_offsets[MESA_VK_MAX_DESCRIPTOR_SETS][64];
      uint32_t push[FD4VK_MAX_PUSH_CONSTANTS / 4];
   } compute;
};

VK_DEFINE_HANDLE_CASTS(fd4vk_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)
VK_DEFINE_HANDLE_CASTS(fd4vk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)
VK_DEFINE_HANDLE_CASTS(fd4vk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)
VK_DEFINE_HANDLE_CASTS(fd4vk_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)
VK_DEFINE_HANDLE_CASTS(fd4vk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

extern const struct vk_command_buffer_ops fd4vk_cmd_buffer_ops;

VkResult fd4vk_queue_submit(struct vk_queue *vk_queue,
                            struct vk_queue_submit *submit);

struct fd_ringbuffer *fd4vk_cs_reserve(struct fd4vk_cmd_buffer *cmd,
                                       uint32_t dwords);

void fd4vk_meta_finish(struct fd4vk_device *device);

enum pipe_format fd4vk_pipe_format(VkFormat vk_format,
                                   VkImageAspectFlags aspect);
uint64_t fd4vk_image_offset(const struct fd4vk_image *image, uint32_t level,
                            uint32_t layer);
void fd4vk_image_view_init(struct fd4vk_image_view *view,
                           struct fd4vk_image *image,
                           VkImageViewType view_type, VkFormat vk_format,
                           VkImageAspectFlags aspects, uint32_t base_level,
                           uint32_t levels, uint32_t base_layer,
                           uint32_t layers, const VkComponentMapping *swizzle);

void *fd4vk_cmd_upload(struct fd4vk_cmd_buffer *cmd, uint32_t size,
                       uint32_t align, struct fd_bo **bo, uint32_t *offset);

void fd4vk_cmd_buffer_emit_ibs(struct fd4vk_cmd_buffer *cmd,
                               struct fd_ringbuffer *primary);

#endif /* FD4VK_PRIVATE_H */

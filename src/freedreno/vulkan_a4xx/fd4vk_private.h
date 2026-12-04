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
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "vk_util.h"

#include "util/list.h"
#include "util/simple_mtx.h"

#include "drm/freedreno_drmif.h"
#include "drm/freedreno_ringbuffer.h"
#include "common/freedreno_dev_info.h"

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

/* One chunk of a command buffer's command stream */
struct fd4vk_cs_chunk {
   struct list_head link;
   struct fd_ringbuffer *ring;
};

struct fd4vk_cmd_buffer {
   struct vk_command_buffer vk;
   struct fd4vk_device *device;
   struct list_head chunks; /* fd4vk_cs_chunk */
   struct fd_ringbuffer *ring; /* the last chunk's ring */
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

extern const struct vk_command_buffer_ops fd4vk_cmd_buffer_ops;

VkResult fd4vk_queue_submit(struct vk_queue *vk_queue,
                            struct vk_queue_submit *submit);

struct fd_ringbuffer *fd4vk_cs_reserve(struct fd4vk_cmd_buffer *cmd,
                                       uint32_t dwords);

void fd4vk_meta_finish(struct fd4vk_device *device);

void fd4vk_cmd_buffer_emit_ibs(struct fd4vk_cmd_buffer *cmd,
                               struct fd_ringbuffer *primary);

#endif /* FD4VK_PRIVATE_H */

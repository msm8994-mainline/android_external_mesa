/*
 * Copyright © 2026 davigamer987
 * SPDX-License-Identifier: MIT
 *
 * Vulkan driver for Adreno 4xx: command buffers and queue submission.
 */

#include <unistd.h>
#include <xf86drm.h>

#include "fd4vk_private.h"
#include "vk_drm_syncobj.h"
#include "util/libsync.h"

#include "util/half_float.h"
#include "util/u_math.h"
#include "a4xx.xml.h"
#include "adreno_common.xml.h"
#include "adreno_pm4.xml.h"

/* Command stream chunks */

static VkResult
fd4vk_cs_new_chunk(struct fd4vk_cmd_buffer *cmd)
{
   struct fd4vk_cs_chunk *chunk =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*chunk), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!chunk)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   chunk->ring = fd_ringbuffer_new_object(cmd->device->pipe,
                                          FD4VK_CS_CHUNK);
   if (!chunk->ring) {
      vk_free(&cmd->vk.pool->alloc, chunk);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   list_addtail(&chunk->link, cmd->cur_chunks);
   cmd->ring = chunk->ring;
   return VK_SUCCESS;
}

/* Room for @dwords more dwords in the current chunk, else a new chunk */
struct fd_ringbuffer *
fd4vk_cs_reserve(struct fd4vk_cmd_buffer *cmd, uint32_t dwords)
{
   if (cmd->ring &&
       cmd->ring->cur + dwords + 4 <= cmd->ring->end)
      return cmd->ring;

   VkResult result = fd4vk_cs_new_chunk(cmd);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return NULL;
   }
   return cmd->ring;
}

/* Call @ring at this point of the command stream; the next commands go to a
 * new chunk after it. IBs nest only two levels on A4xx (the submit's primary
 * ring calls the chunks), so a render pass is replayed per tile this way
 * rather than by an IB from a chunk. */
void
fd4vk_cmd_add_ref(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring)
{
   struct fd4vk_cs_chunk *chunk =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*chunk), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!chunk) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   chunk->ring = ring;
   chunk->ref = true;
   list_addtail(&chunk->link, cmd->cur_chunks);
   cmd->ring = NULL;
}

void *
fd4vk_cmd_upload(struct fd4vk_cmd_buffer *cmd, uint32_t size, uint32_t align,
                 struct fd_bo **bo, uint32_t *offset)
{
   uint32_t start = ALIGN_POT(cmd->upload_offset, align);

   if (!cmd->upload_bo || start + size > cmd->upload_size) {
      uint32_t bo_size = MAX2(64 * 1024, ALIGN_POT(size, 4096));
      struct fd4vk_upload_bo *ubo =
         vk_zalloc(&cmd->vk.pool->alloc, sizeof(*ubo), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!ubo)
         goto fail;
      ubo->bo = fd_bo_new(cmd->device->dev, bo_size, 0, "vk upload");
      if (!ubo->bo) {
         vk_free(&cmd->vk.pool->alloc, ubo);
         goto fail;
      }
      list_addtail(&ubo->link, &cmd->upload_bos);
      cmd->upload_bo = ubo->bo;
      cmd->upload_map = fd_bo_map(ubo->bo);
      cmd->upload_size = bo_size;
      start = 0;
   }

   *bo = cmd->upload_bo;
   *offset = start;
   cmd->upload_offset = start + size;
   return cmd->upload_map + start;

fail:
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return NULL;
}

static void
fd4vk_upload_free(struct fd4vk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct fd4vk_upload_bo, ubo, &cmd->upload_bos,
                            link) {
      fd_bo_del(ubo->bo);
      list_del(&ubo->link);
      vk_free(&cmd->vk.pool->alloc, ubo);
   }
   cmd->upload_bo = NULL;
   cmd->upload_map = NULL;
   cmd->upload_offset = cmd->upload_size = 0;
}

static void
fd4vk_chunks_free(struct fd4vk_cmd_buffer *cmd, struct list_head *chunks)
{
   list_for_each_entry_safe(struct fd4vk_cs_chunk, chunk, chunks, link) {
      if (!chunk->ref)
         fd_ringbuffer_del(chunk->ring);
      list_del(&chunk->link);
      vk_free(&cmd->vk.pool->alloc, chunk);
   }
}

static void
fd4vk_cs_free(struct fd4vk_cmd_buffer *cmd)
{
   fd4vk_upload_free(cmd);
   fd4vk_chunks_free(cmd, &cmd->chunks);
   fd4vk_chunks_free(cmd, &cmd->gfx_state.pass_chunks);
   fd4vk_chunks_free(cmd, &cmd->gfx_state.bin_chunks);
   fd4vk_chunks_free(cmd, &cmd->retired_chunks);
   util_dynarray_clear(&cmd->gfx_state.bin_patches);
   util_dynarray_clear(&cmd->gfx_state.layer_clears);
   cmd->gfx_state.bin_ring = NULL;
   cmd->ring = NULL;
   cmd->cur_chunks = &cmd->chunks;
   cmd->gfx_state.rendering = false;
}

void
fd4vk_cmd_buffer_emit_ibs(struct fd4vk_cmd_buffer *cmd,
                          struct fd_ringbuffer *primary)
{
   list_for_each_entry(struct fd4vk_cs_chunk, chunk, &cmd->chunks, link) {
      struct fd_ringbuffer *ring = chunk->ring;

      if (ring->cur == ring->start)
         continue;

      unsigned count = fd_ringbuffer_cmd_count(ring);
      for (unsigned i = 0; i < count; i++) {
         /* As the A4xx GL driver: prefetching IB, then a type-2 NOP */
         OUT_PKT3(primary, CP_INDIRECT_BUFFER_PFE, 2);
         uint32_t dwords = fd_ringbuffer_emit_reloc_ring_full(primary, ring, i) / 4;
         OUT_RING(primary, dwords);
         OUT_PKT2(primary);
      }
   }
}

/* Command buffer lifetime */

static VkResult
fd4vk_cmd_buffer_create(struct vk_command_pool *pool,
                        VkCommandBufferLevel level,
                        struct vk_command_buffer **cmd_buffer_out)
{
   struct fd4vk_device *device =
      container_of(pool->base.device, struct fd4vk_device, vk);
   struct fd4vk_cmd_buffer *cmd;

   cmd = vk_zalloc(&pool->alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmd)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init(pool, &cmd->vk,
                                            &fd4vk_cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return result;
   }

   cmd->device = device;
   list_inithead(&cmd->chunks);
   list_inithead(&cmd->upload_bos);
   list_inithead(&cmd->gfx_state.pass_chunks);
   list_inithead(&cmd->gfx_state.bin_chunks);
   util_dynarray_init(&cmd->gfx_state.bin_patches, NULL);
   util_dynarray_init(&cmd->gfx_state.layer_clears, NULL);
   list_inithead(&cmd->retired_chunks);
   cmd->cur_chunks = &cmd->chunks;

   *cmd_buffer_out = &cmd->vk;
   return VK_SUCCESS;
}

static void
fd4vk_cmd_buffer_reset(struct vk_command_buffer *vk_cmd,
                       VkCommandBufferResetFlags flags)
{
   struct fd4vk_cmd_buffer *cmd =
      container_of(vk_cmd, struct fd4vk_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd->vk);
   fd4vk_cs_free(cmd);
}

static void
fd4vk_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct fd4vk_cmd_buffer *cmd =
      container_of(vk_cmd, struct fd4vk_cmd_buffer, vk);

   fd4vk_cs_free(cmd);
   util_dynarray_fini(&cmd->gfx_state.bin_patches);
   util_dynarray_fini(&cmd->gfx_state.layer_clears);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&cmd->vk.pool->alloc, cmd);
}

const struct vk_command_buffer_ops fd4vk_cmd_buffer_ops = {
   .create = fd4vk_cmd_buffer_create,
   .reset = fd4vk_cmd_buffer_reset,
   .destroy = fd4vk_cmd_buffer_destroy,
};

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                         const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);

   vk_command_buffer_reset(&cmd->vk);
   fd4vk_cs_free(cmd);
   cmd->restored = false;
   cmd->gfx_restored = false;
   memset(&cmd->compute, 0, sizeof(cmd->compute));
   memset(&cmd->gfx, 0, sizeof(cmd->gfx));
   memset(cmd->gfx_state.vb, 0, sizeof(cmd->gfx_state.vb));
   memset(&cmd->gfx_state.ib, 0, sizeof(cmd->gfx_state.ib));
   cmd->vk.dynamic_graphics_state.vi = &cmd->gfx_state.vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations = &cmd->gfx_state.sl;
   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   return vk_command_buffer_end(&cmd->vk);
}

/* Transfer commands on the command processor */

/* Write @count dwords of @value (or of @data) to @mem + @offset */
static void
fd4vk_emit_mem_write(struct fd4vk_cmd_buffer *cmd,
                     struct fd4vk_device_memory *mem, uint64_t offset,
                     const uint32_t *data, uint32_t value, uint64_t count)
{
   /* Keep packets small: the CP takes up to 16K dwords per packet, but
    * small ones keep chunks from overflowing */
   const uint32_t max = 256;

   while (count) {
      uint32_t n = MIN2(count, max);
      struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, n + 2);
      if (!ring)
         return;

      OUT_PKT3(ring, CP_MEM_WRITE, n + 1);
      OUT_RELOC(ring, mem->bo, offset, 0, 0);
      for (uint32_t i = 0; i < n; i++)
         OUT_RING(ring, data ? data[i] : value);

      if (data)
         data += n;
      offset += 4ull * n;
      count -= n;
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                    VkDeviceSize dstOffset, VkDeviceSize fillSize,
                    uint32_t data)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, dstBuffer);

   fillSize = vk_buffer_range(&buffer->vk, dstOffset, fillSize) & ~3ull;
   fd4vk_emit_mem_write(cmd, buffer->mem, buffer->offset + dstOffset, NULL,
                        data, fillSize / 4);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                      VkDeviceSize dstOffset, VkDeviceSize dataSize,
                      const void *pData)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, dstBuffer);

   fd4vk_emit_mem_write(cmd, buffer->mem, buffer->offset + dstOffset, pData,
                        0, dataSize / 4);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                          const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);

   /* In a pass, input attachments (read from memory) must see what the
    * pass rendered so far: the pass goes on in a new one */
   if (cmd->gfx_state.rendering) {
      VkAccessFlags2 dst = 0;
      for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++)
         dst |= pDependencyInfo->pMemoryBarriers[i].dstAccessMask;
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++)
         dst |= pDependencyInfo->pImageMemoryBarriers[i].dstAccessMask;
      if (dst & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)
         fd4vk_cmd_split_pass(cmd);
   }

   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 10);

   /* Drain, write back the caches and drop stale UCHE lines */
   if (ring) {
      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
      OUT_PKT0(ring, REG_A4XX_UCHE_INVALIDATE0, 2);
      OUT_RING(ring, 0x00000000);
      OUT_RING(ring, 0x00000012);
   }
}

/* Queue */

/* A timeline point signalled by the fence of a submit */
static VkResult
signal_timeline_point(struct fd4vk_device *device, struct vk_sync *sync,
                      uint64_t value, int fence_fd)
{
   struct vk_drm_syncobj *sobj = vk_sync_as_drm_syncobj(sync);
   int fd = device->pdev->fd;
   uint32_t tmp;

   if (!sobj || drmSyncobjCreate(fd, 0, &tmp))
      return vk_errorf(device, VK_ERROR_UNKNOWN, "timeline signal");
   int ret = drmSyncobjImportSyncFile(fd, tmp, fence_fd);
   if (!ret)
      ret = drmSyncobjTransfer(fd, sobj->syncobj, value, tmp, 0, 0);
   drmSyncobjDestroy(fd, tmp);
   return ret ? vk_errorf(device, VK_ERROR_UNKNOWN, "timeline signal: %m")
              : VK_SUCCESS;
}

VkResult
fd4vk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct fd4vk_queue *queue = container_of(vk_queue, struct fd4vk_queue, vk);
   struct fd4vk_device *device =
      container_of(vk_queue->base.device, struct fd4vk_device, vk);
   VkResult result = VK_SUCCESS;

   /* Binary waits become one sync file the kernel waits for before the
    * submit runs (or that work-less submits signal with); timeline waits,
    * and payloads with nothing to export, are resolved on the CPU */
   int in_fence_fd = -1;
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      struct vk_sync *sync = submit->waits[i].sync;
      int fd = -1;
      if (!(sync->flags & VK_SYNC_IS_TIMELINE) &&
          vk_sync_export_sync_file(&device->vk, sync, &fd) == VK_SUCCESS) {
         if (fd < 0)
            continue;
         int ret = sync_accumulate("fd4vk", &in_fence_fd, fd);
         close(fd);
         if (!ret)
            continue;
      }
      result = vk_sync_wait(&device->vk, sync, submit->waits[i].wait_value,
                            VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      if (result != VK_SUCCESS) {
         if (in_fence_fd >= 0)
            close(in_fence_fd);
         return result;
      }
   }

   int fence_fd = -1;

   if (submit->command_buffer_count) {
      simple_mtx_lock(&device->submit_lock);
      struct fd_submit *fsub = fd_submit_new(queue->pipe);
      struct fd_ringbuffer *primary = fd_submit_new_ringbuffer(
         fsub, 0x1000, FD_RINGBUFFER_PRIMARY | FD_RINGBUFFER_GROWABLE);

      for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
         struct fd4vk_cmd_buffer *cmd = container_of(
            submit->command_buffers[i], struct fd4vk_cmd_buffer, vk);
         fd4vk_cmd_buffer_emit_ibs(cmd, primary);
      }

      /* Memory shaders reach through buffer device addresses */
      simple_mtx_lock(&device->bda_lock);
      list_for_each_entry(struct fd4vk_device_memory, mem, &device->bda_mems, bda_link)
         fd_ringbuffer_attach_bo(primary, mem->bo);
      simple_mtx_unlock(&device->bda_lock);

      /* Write shader results back to memory before the fence */
      OUT_PKT3(primary, CP_EVENT_WRITE, 1);
      OUT_RING(primary, CACHE_FLUSH);
      OUT_PKT3(primary, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(primary, 0);

      struct fd_fence *fence = fd_submit_flush(fsub, in_fence_fd, true);
      fd_ringbuffer_del(primary);
      fd_submit_del(fsub);
      simple_mtx_unlock(&device->submit_lock);
      if (in_fence_fd >= 0) {
         close(in_fence_fd);
         in_fence_fd = -1;
      }
      if (!fence)
         return vk_queue_set_lost(&queue->vk, "submit failed");

      util_queue_fence_wait(&fence->ready);
      if (fence->fence_fd >= 0) {
         if (queue->last_fence_fd >= 0)
            close(queue->last_fence_fd);
         queue->last_fence_fd = dup(fence->fence_fd);
      }
      fd_fence_del(fence);
   }

   if (queue->last_fence_fd >= 0)
      fence_fd = dup(queue->last_fence_fd);
   /* Work-less: done when the waits and the earlier work are */
   if (in_fence_fd >= 0) {
      if (fence_fd < 0 || sync_accumulate("fd4vk", &fence_fd, in_fence_fd)) {
         if (fence_fd >= 0)
            close(fence_fd);
         fence_fd = in_fence_fd;
      } else {
         close(in_fence_fd);
      }
      in_fence_fd = -1;
   }

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      struct vk_sync *sync = submit->signals[i].sync;
      uint64_t value = submit->signals[i].signal_value;

      if (fence_fd < 0)
         result = vk_sync_signal(&device->vk, sync, value);
      else if (sync->flags & VK_SYNC_IS_TIMELINE)
         result = signal_timeline_point(device, sync, value, fence_fd);
      else
         result = vk_sync_import_sync_file(&device->vk, sync, fence_fd);
      if (result != VK_SUCCESS)
         break;
   }

   if (fence_fd >= 0)
      close(fence_fd);

   return result;
}

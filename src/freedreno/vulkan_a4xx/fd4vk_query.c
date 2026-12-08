/*
 * Copyright © 2026 davigamer987
 * SPDX-License-Identifier: MIT
 *
 * Vulkan driver for Adreno 4xx: events and query pools.
 */

#include "fd4vk_private.h"

#include "util/half_float.h"
#include "util/os_time.h"
#include "util/u_math.h"
#include "vk_query_pool.h"

#include "a4xx.xml.h"
#include "adreno_common.xml.h"
#include "adreno_pm4.xml.h"

/* Events: one dword in a buffer object, set and reset by the CP after the
 * work before it is done. The queue runs in order, so waits only need to
 * drain the GPU. */

struct fd4vk_event {
   struct vk_object_base base;
   struct fd_bo *bo;
   volatile uint32_t *map;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateEvent(VkDevice _device, const VkEventCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator, VkEvent *pEvent)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct fd4vk_event *event =
      vk_object_zalloc(&device->vk, pAllocator, sizeof(*event),
                       VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   event->bo = fd_bo_new(device->dev, 4096, 0, "vk event");
   if (!event->bo) {
      vk_object_free(&device->vk, pAllocator, event);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   event->map = fd_bo_map(event->bo);
   *event->map = 0;
   *pEvent = fd4vk_event_to_handle(event);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyEvent(VkDevice _device, VkEvent _event,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_event, event, _event);

   if (!event)
      return;
   fd_bo_del(event->bo);
   vk_object_free(&device->vk, pAllocator, event);
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(fd4vk_event, event, _event);
   return *event->map ? VK_EVENT_SET : VK_EVENT_RESET;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_SetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(fd4vk_event, event, _event);
   *event->map = 1;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_ResetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(fd4vk_event, event, _event);
   *event->map = 0;
   return VK_SUCCESS;
}

/* Write @value to @bo + @offset once the GPU is idle */
static void
emit_write_after_idle(struct fd4vk_cmd_buffer *cmd, struct fd_bo *bo,
                      uint32_t offset, const uint32_t *values, uint32_t count)
{
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 8 + count);
   if (!ring)
      return;

   OUT_PKT3(ring, CP_EVENT_WRITE, 1);
   OUT_RING(ring, CACHE_FLUSH);
   OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
   OUT_RING(ring, 0);
   OUT_PKT3(ring, CP_MEM_WRITE, 1 + count);
   OUT_RELOC(ring, bo, offset, 0, 0);
   for (uint32_t i = 0; i < count; i++)
      OUT_RING(ring, values[i]);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdSetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                   const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_event, event, _event);
   const uint32_t one = 1;
   emit_write_after_idle(cmd, event->bo, 0, &one, 1);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdResetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                     VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_event, event, _event);
   const uint32_t zero = 0;
   emit_write_after_idle(cmd, event->bo, 0, &zero, 1);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdWaitEvents2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                     const VkEvent *pEvents,
                     const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);

   /* Events set by the host before the submit are already set; events set
    * by earlier commands are set once the GPU drains */
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 8);
   if (!ring)
      return;
   OUT_PKT3(ring, CP_EVENT_WRITE, 1);
   OUT_RING(ring, CACHE_FLUSH);
   OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
   OUT_RING(ring, 0);
}

/* Query pools: per query, a 64-bit result and a 64-bit availability */

struct fd4vk_query_pool {
   struct vk_query_pool vk;
   struct fd_bo *bo;
   volatile uint64_t *map;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

#define QUERY_SLOT FD4VK_QUERY_SLOT
#define QUERY_RESULT(q) ((q) * QUERY_SLOT)
#define QUERY_AVAIL(q) ((q) * QUERY_SLOT + 8)

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateQueryPool(VkDevice _device, const VkQueryPoolCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct fd4vk_query_pool *pool =
      vk_query_pool_create(&device->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t size = MAX2(pCreateInfo->queryCount * QUERY_SLOT, 4096);
   pool->bo = fd_bo_new(device->dev, size, 0, "vk query pool");
   if (!pool->bo) {
      vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   pool->map = fd_bo_map(pool->bo);
   memset((void *)pool->map, 0, size);
   *pQueryPool = fd4vk_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyQueryPool(VkDevice _device, VkQueryPool _pool,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);

   if (!pool)
      return;
   fd_bo_del(pool->bo);
   vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_ResetQueryPool(VkDevice _device, VkQueryPool _pool, uint32_t first,
                     uint32_t count)
{
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);
   memset((void *)&pool->map[first * QUERY_SLOT / 8], 0, count * QUERY_SLOT);
}

static void
write_result(void *dst, uint32_t i, uint64_t v, VkQueryResultFlags flags)
{
   if (flags & VK_QUERY_RESULT_64_BIT)
      ((uint64_t *)dst)[i] = v;
   else
      ((uint32_t *)dst)[i] = (uint32_t)v;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_GetQueryPoolResults(VkDevice _device, VkQueryPool _pool,
                          uint32_t firstQuery, uint32_t queryCount,
                          size_t dataSize, void *pData, VkDeviceSize stride,
                          VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);
   VkResult result = VK_SUCCESS;

   if (vk_device_is_lost(&device->vk))
      return VK_ERROR_DEVICE_LOST;

   for (uint32_t i = 0; i < queryCount; i++) {
      uint32_t q = firstQuery + i;
      volatile uint64_t *avail = &pool->map[QUERY_AVAIL(q) / 8];
      uint8_t *dst = (uint8_t *)pData + i * stride;

      if ((flags & VK_QUERY_RESULT_WAIT_BIT) && !*avail) {
         int64_t deadline = os_time_get_nano() + 2000000000ll;
         while (!*avail && os_time_get_nano() < deadline)
            os_time_sleep(50);
         if (!*avail)
            return vk_device_set_lost(&device->vk, "query wait timed out");
      }

      bool available = *avail != 0;
      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
         write_result(dst, 0, pool->map[QUERY_RESULT(q) / 8], flags);
      if (!available)
         result = VK_NOT_READY;
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         write_result(dst, 1, available, flags);
   }
   return result;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                        uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);

   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t zero[4] = { 0 };
      emit_write_after_idle(cmd, pool->bo, QUERY_RESULT(firstQuery + i), zero, 4);
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                              uint32_t query, VkQueryControlFlags flags,
                              uint32_t index)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);

   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION)
      fd4vk_cmd_occlusion_begin(cmd, pool->bo, QUERY_RESULT(query));
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                            uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);

   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION) {
      fd4vk_cmd_occlusion_end(cmd, pool->bo, QUERY_RESULT(query));
      return;
   }
   const uint32_t one[2] = { 1, 0 };
   emit_write_after_idle(cmd, pool->bo, QUERY_AVAIL(query), one, 2);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                         VkPipelineStageFlags2 stage, VkQueryPool _pool,
                         uint32_t query)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 12);
   if (!ring)
      return;

   /* The GPU cycle counter the kernel selects for CP perfcounter 0
    * (CP_ALWAYS_COUNT), as the A4xx GL driver's timestamp queries; read
    * once the work before it is done */
   OUT_PKT3(ring, CP_EVENT_WRITE, 1);
   OUT_RING(ring, CACHE_FLUSH);
   OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
   OUT_RING(ring, 0);
   OUT_PKT3(ring, CP_REG_TO_MEM, 2);
   OUT_RING(ring, CP_REG_TO_MEM_0_REG(REG_A4XX_RBBM_PERFCTR_CP_0_LO) |
                     CP_REG_TO_MEM_0_64B | CP_REG_TO_MEM_0_CNT(2));
   OUT_RELOC(ring, pool->bo, QUERY_RESULT(query), 0, 0);

   const uint32_t avail[2] = { 1, 0 };
   emit_write_after_idle(cmd, pool->bo, QUERY_AVAIL(query), avail, 2);

   /* Multiview: one query per view; the others get 0 */
   const struct fd4vk_gfx_state *g = &cmd->gfx_state;
   if (g->rendering && g->view_mask) {
      for (uint32_t k = 1; k < util_bitcount(g->view_mask); k++) {
         const uint32_t zero_avail[4] = { 0, 0, 1, 0 };
         emit_write_after_idle(cmd, pool->bo, QUERY_RESULT(query + k),
                               zero_avail, 4);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                              uint32_t firstQuery, uint32_t queryCount,
                              VkBuffer dstBuffer, VkDeviceSize dstOffset,
                              VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_query_pool, pool, _pool);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, dstBuffer);
   bool is64 = flags & VK_QUERY_RESULT_64_BIT;

   for (uint32_t i = 0; i < queryCount; i++) {
      uint32_t q = firstQuery + i;
      uint64_t dst = buffer->offset + dstOffset + i * stride;
      struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 32);
      if (!ring)
         return;

      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);

      /* result (and availability) dwords, copied by the CP */
      uint32_t words = is64 ? 2 : 1;
      for (uint32_t w = 0; w < words; w++) {
         OUT_PKT3(ring, CP_MEM_TO_MEM, 3);
         OUT_RING(ring, 0);
         OUT_RELOC(ring, buffer->mem->bo, dst + 4 * w, 0, 0);
         OUT_RELOC(ring, pool->bo, QUERY_RESULT(q) + 4 * w, 0, 0);
      }
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         for (uint32_t w = 0; w < words; w++) {
            OUT_PKT3(ring, CP_MEM_TO_MEM, 3);
            OUT_RING(ring, 0);
            OUT_RELOC(ring, buffer->mem->bo, dst + 4 * (words + w), 0, 0);
            OUT_RELOC(ring, pool->bo, QUERY_AVAIL(q) + 4 * w, 0, 0);
         }
      }
   }
}

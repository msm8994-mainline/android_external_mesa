/*
 * Copyright © 2026 davigamer987
 * SPDX-License-Identifier: MIT
 *
 * Vulkan driver for Adreno 4xx: buffer descriptors and compute
 * pipelines (SPIR-V -> NIR -> ir3), dispatched as the A4xx GL driver does
 * (fd4_compute.c).
 */

#include "fd4vk_private.h"

#include "util/half_float.h"
#include "util/u_math.h"

#include "a4xx.xml.h"
#include "adreno_common.xml.h"
#include "adreno_pm4.xml.h"

#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_shader.h"
#include "nir/nir_builder.h"
#include "spirv/nir_spirv.h"
#include "vk_descriptor_set_layout.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"

#include "fd4vk_copy_spv.h"

/* Descriptor set layouts: uniform and storage buffers */

struct fd4vk_set_binding {
   VkDescriptorType type;
   uint32_t count;
   uint32_t first; /* index of its first descriptor in the set */
};

struct fd4vk_set_layout {
   struct vk_descriptor_set_layout vk;
   uint32_t binding_count;
   uint32_t descriptor_count;
   struct fd4vk_set_binding bindings[];
};

struct fd4vk_descriptor {
   struct fd_bo *bo;
   uint32_t offset;
   uint32_t range;
};

struct fd4vk_descriptor_set {
   struct vk_object_base base;
   struct list_head link; /* in its pool */
   struct fd4vk_set_layout *layout;
   struct fd4vk_descriptor descs[];
};

struct fd4vk_descriptor_pool {
   struct vk_object_base base;
   struct list_head sets;
};

struct fd4vk_pipeline {
   struct vk_object_base base;
   struct ir3_shader *shader;
   struct ir3_shader_variant *v;
   struct fd_bo *bo;
   uint32_t local_size[3];
   /* SSBO slot of each (set, binding); the slots of a binding's array
    * elements follow it */
   uint32_t slot_base[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint32_t ssbo_count;
   /* UBO index of each (set, binding), likewise */
   uint32_t ubo_base[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint32_t ubo_count;
   uint32_t set_count;
   /* First const register (vec4) of the push constants */
   uint32_t push_base_vec4;
   bool has_push;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_set_layout, vk.base, VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(fd4vk_pipeline, base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

static bool
fd4vk_is_ssbo(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

static bool
fd4vk_is_ubo(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
}

static bool
fd4vk_is_dynamic(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateDescriptorSetLayout(VkDevice _device,
                                const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                const VkAllocationCallbacks *pAllocator,
                                VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   uint32_t n = 0;

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++)
      n = MAX2(n, pCreateInfo->pBindings[i].binding + 1);
   if (n > 32)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct fd4vk_set_layout *layout = vk_descriptor_set_layout_zalloc(
      &device->vk, sizeof(*layout) + n * sizeof(layout->bindings[0]),
      pCreateInfo);
   if (!layout)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   layout->binding_count = n;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      layout->bindings[b->binding].type = b->descriptorType;
      layout->bindings[b->binding].count = b->descriptorCount;
   }
   for (uint32_t i = 0; i < n; i++) {
      layout->bindings[i].first = layout->descriptor_count;
      layout->descriptor_count += layout->bindings[i].count;
   }

   *pSetLayout = fd4vk_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_GetDescriptorSetLayoutSupport(VkDevice _device,
                                    const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                    VkDescriptorSetLayoutSupport *pSupport)
{
   bool ok = true;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++)
      ok &= (fd4vk_is_ssbo(pCreateInfo->pBindings[i].descriptorType) ||
             fd4vk_is_ubo(pCreateInfo->pBindings[i].descriptorType)) &&
            pCreateInfo->pBindings[i].binding < 32;
   pSupport->supported = ok;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateDescriptorPool(VkDevice _device,
                           const VkDescriptorPoolCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *pAllocator,
                           VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct fd4vk_descriptor_pool *pool =
      vk_object_zalloc(&device->vk, pAllocator, sizeof(*pool),
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);
   *pDescriptorPool = fd4vk_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static void
fd4vk_set_free(struct fd4vk_device *device, struct fd4vk_descriptor_set *set)
{
   list_del(&set->link);
   vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   vk_object_free(&device->vk, NULL, set);
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_ResetDescriptorPool(VkDevice _device, VkDescriptorPool descriptorPool,
                          VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_descriptor_pool, pool, descriptorPool);

   list_for_each_entry_safe(struct fd4vk_descriptor_set, set, &pool->sets, link)
      fd4vk_set_free(device, set);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyDescriptorPool(VkDevice _device, VkDescriptorPool _pool,
                            const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_descriptor_pool, pool, _pool);

   if (!pool)
      return;
   fd4vk_ResetDescriptorPool(_device, _pool, 0);
   vk_object_free(&device->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_AllocateDescriptorSets(VkDevice _device,
                             const VkDescriptorSetAllocateInfo *pAllocateInfo,
                             VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(fd4vk_set_layout, layout, pAllocateInfo->pSetLayouts[i]);
      struct fd4vk_descriptor_set *set = vk_object_zalloc(
         &device->vk, NULL,
         sizeof(*set) + layout->descriptor_count * sizeof(set->descs[0]),
         VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set) {
         for (uint32_t j = 0; j < i; j++) {
            VK_FROM_HANDLE(fd4vk_descriptor_set, s, pDescriptorSets[j]);
            fd4vk_set_free(device, s);
            pDescriptorSets[j] = VK_NULL_HANDLE;
         }
         return vk_error(device, VK_ERROR_OUT_OF_POOL_MEMORY);
      }
      set->layout = layout;
      vk_descriptor_set_layout_ref(&layout->vk);
      list_addtail(&set->link, &pool->sets);
      pDescriptorSets[i] = fd4vk_descriptor_set_to_handle(set);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_FreeDescriptorSets(VkDevice _device, VkDescriptorPool descriptorPool,
                         uint32_t count, const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);

   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(fd4vk_descriptor_set, set, pDescriptorSets[i]);
      if (set)
         fd4vk_set_free(device, set);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_UpdateDescriptorSets(VkDevice _device, uint32_t writeCount,
                           const VkWriteDescriptorSet *pWrites,
                           uint32_t copyCount,
                           const VkCopyDescriptorSet *pCopies)
{
   for (uint32_t i = 0; i < writeCount; i++) {
      const VkWriteDescriptorSet *w = &pWrites[i];
      VK_FROM_HANDLE(fd4vk_descriptor_set, set, w->dstSet);
      uint32_t binding = w->dstBinding, elem = w->dstArrayElement;

      for (uint32_t j = 0; j < w->descriptorCount; j++) {
         /* Overflow into the following bindings, as the spec allows */
         while (elem >= set->layout->bindings[binding].count) {
            elem -= set->layout->bindings[binding].count;
            binding++;
         }
         if (!fd4vk_is_ssbo(w->descriptorType) &&
             !fd4vk_is_ubo(w->descriptorType)) {
            elem++;
            continue;
         }

         const VkDescriptorBufferInfo *bi = &w->pBufferInfo[j];
         VK_FROM_HANDLE(fd4vk_buffer, buffer, bi->buffer);
         struct fd4vk_descriptor *d =
            &set->descs[set->layout->bindings[binding].first + elem];
         d->bo = buffer ? buffer->mem->bo : NULL;
         d->offset = buffer ? buffer->offset + bi->offset : 0;
         d->range = buffer ? vk_buffer_range(&buffer->vk, bi->offset,
                                             bi->range) : 0;
         elem++;
      }
   }

   for (uint32_t i = 0; i < copyCount; i++) {
      const VkCopyDescriptorSet *c = &pCopies[i];
      VK_FROM_HANDLE(fd4vk_descriptor_set, src, c->srcSet);
      VK_FROM_HANDLE(fd4vk_descriptor_set, dst, c->dstSet);
      uint32_t s = src->layout->bindings[c->srcBinding].first +
                   c->srcArrayElement;
      uint32_t d = dst->layout->bindings[c->dstBinding].first +
                   c->dstArrayElement;
      memcpy(&dst->descs[d], &src->descs[s],
             c->descriptorCount * sizeof(dst->descs[0]));
   }
}

/* SPIR-V to ir3 */

struct lower_desc_state {
   struct fd4vk_pipeline *pipeline;
};

/* vulkan_resource_index(set, binding, index) -> vec2(SSBO slot, 0) */
static bool
lower_descriptor_intrin(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct fd4vk_pipeline *pipeline = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      b->cursor = nir_before_instr(&intr->instr);
      uint32_t set = nir_intrinsic_desc_set(intr);
      uint32_t binding = nir_intrinsic_binding(intr);
      uint32_t base = fd4vk_is_ubo(nir_intrinsic_desc_type(intr))
                         ? pipeline->ubo_base[set][binding]
                         : pipeline->slot_base[set][binding];
      nir_def *slot = nir_iadd_imm(b, intr->src[0].ssa, base);
      nir_def_replace(&intr->def, nir_vec2(b, slot, nir_imm_int(b, 0)));
      return true;
   }
   case nir_intrinsic_load_global_invocation_id: {
      /* ir3 on A4xx has no global ID: workgroup ID * size + local ID */
      b->cursor = nir_before_instr(&intr->instr);
      const uint16_t *wg = b->shader->info.workgroup_size;
      nir_def *size = nir_imm_ivec3(b, wg[0], wg[1], wg[2]);
      nir_def *id = nir_iadd(
         b, nir_imul(b, nir_load_workgroup_id(b), size),
         nir_load_local_invocation_id(b));
      nir_def_replace(&intr->def, nir_u2uN(b, id, intr->def.bit_size));
      return true;
   }
   case nir_intrinsic_load_base_workgroup_id:
   case nir_intrinsic_load_base_global_invocation_id:
      /* vkCmdDispatchBase offsets go into HLSQ_CL_NDRANGE instead */
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_imm_zero(b, 3, intr->def.bit_size));
      return true;
   case nir_intrinsic_load_vulkan_descriptor:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   default:
      return false;
   }
}

/* Push constants live in the const file at push_base_vec4 */
static bool
lower_push_constant(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct fd4vk_pipeline *pipeline = data;

   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *dword = nir_ushr_imm(
      b, nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr)), 2);
   nir_def *load = nir_load_const_ir3(b, intr->def.num_components,
                                      intr->def.bit_size, dword,
                                      .base = pipeline->push_base_vec4 * 4);
   nir_def_replace(&intr->def, load);
   return true;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateComputePipelines(VkDevice _device, VkPipelineCache pipelineCache,
                             uint32_t count,
                             const VkComputePipelineCreateInfo *pCreateInfos,
                             const VkAllocationCallbacks *pAllocator,
                             VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   struct ir3_compiler *compiler = device->pdev->compiler;
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   for (uint32_t i = 0; i < count; i++) {
      const VkComputePipelineCreateInfo *ci = &pCreateInfos[i];
      VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);

      struct fd4vk_pipeline *pipeline =
         vk_object_zalloc(&device->vk, pAllocator, sizeof(*pipeline),
                          VK_OBJECT_TYPE_PIPELINE);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }

      /* SSBO slots and UBO indices: the buffers of each set in order */
      uint32_t slot = 0, ubo = 0;
      pipeline->set_count = layout->set_count;
      for (uint32_t s = 0; s < layout->set_count; s++) {
         struct fd4vk_set_layout *sl = container_of(
            layout->set_layouts[s], struct fd4vk_set_layout, vk);
         if (!layout->set_layouts[s])
            continue;
         for (uint32_t b = 0; b < sl->binding_count; b++) {
            pipeline->slot_base[s][b] = slot;
            pipeline->ubo_base[s][b] = ubo;
            if (fd4vk_is_ssbo(sl->bindings[b].type))
               slot += sl->bindings[b].count;
            else if (fd4vk_is_ubo(sl->bindings[b].type))
               ubo += sl->bindings[b].count;
         }
      }
      pipeline->ssbo_count = slot;
      pipeline->ubo_count = ubo;

      uint32_t push_size = 0;
      for (uint32_t r = 0; r < layout->push_range_count; r++)
         push_size = MAX2(push_size, layout->push_ranges[r].offset +
                                        layout->push_ranges[r].size);
      pipeline->has_push = push_size > 0;

      struct ir3_shader_options options = {
         .api_wavesize = IR3_SINGLE_OR_DOUBLE,
         .real_wavesize = IR3_SINGLE_OR_DOUBLE,
      };
      if (pipeline->has_push) {
         ir3_const_alloc(&options.const_allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                         align(DIV_ROUND_UP(FD4VK_MAX_PUSH_CONSTANTS, 16),
                               compiler->const_upload_unit),
                         compiler->const_upload_unit);
         pipeline->push_base_vec4 =
            options.const_allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4;
      }

      const struct spirv_to_nir_options spirv_options = {
         .environment = NIR_SPIRV_VULKAN,
         .ubo_addr_format = nir_address_format_32bit_index_offset,
         .ssbo_addr_format = nir_address_format_32bit_index_offset,
         .phys_ssbo_addr_format = nir_address_format_64bit_global,
         .push_const_addr_format = nir_address_format_32bit_offset,
         .shared_addr_format = nir_address_format_32bit_offset,
      };

      nir_shader *nir;
      result = vk_pipeline_shader_stage_to_nir(
         &device->vk, 0, &ci->stage, &spirv_options,
         ir3_get_compiler_options(compiler), NULL, &nir);
      if (result != VK_SUCCESS) {
         vk_object_free(&device->vk, pAllocator, pipeline);
         break;
      }

      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               shared_var_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_descriptor_intrin,
               nir_metadata_control_flow, pipeline);
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_ssbo | nir_var_mem_ubo,
               nir_address_format_32bit_index_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_constant,
               nir_metadata_control_flow, pipeline);
      nir->info.num_ubos = pipeline->ubo_count;

      for (int c = 0; c < 3; c++)
         pipeline->local_size[c] = nir->info.workgroup_size[c];
      unsigned shared_size = nir->info.shared_size;

      struct ir3_shader_nir_options nir_options = { 0 };
      ir3_finalize_nir(compiler, &nir_options, nir);

      pipeline->shader = ir3_shader_from_nir(compiler, nir, &options, NULL);
      pipeline->shader->cs.req_local_mem = shared_size;

      struct ir3_shader_key key = { 0 };
      bool created;
      pipeline->v = ir3_shader_get_variant(pipeline->shader, &key, false,
                                           false, &created);
      if (!pipeline->v) {
         ir3_shader_destroy(pipeline->shader);
         vk_object_free(&device->vk, pAllocator, pipeline);
         result = vk_error(device, VK_ERROR_UNKNOWN);
         break;
      }

      pipeline->bo = fd_bo_new(device->dev, pipeline->v->info.size,
                               FD_BO_GPUREADONLY, "vk compute shader");
      memcpy(fd_bo_map(pipeline->bo), pipeline->v->bin,
             pipeline->v->info.size);

      pPipelines[i] = fd4vk_pipeline_to_handle(pipeline);
   }

   return result;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyPipeline(VkDevice _device, VkPipeline _pipeline,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_pipeline, pipeline, _pipeline);

   if (!pipeline)
      return;
   fd_bo_del(pipeline->bo);
   ir3_shader_destroy(pipeline->shader);
   vk_object_free(&device->vk, pAllocator, pipeline);
}

/* Command buffer state for compute */

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdBindPipeline(VkCommandBuffer commandBuffer,
                      VkPipelineBindPoint pipelineBindPoint,
                      VkPipeline _pipeline)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_pipeline, pipeline, _pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      cmd->compute.pipeline = pipeline;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                            VkPipelineBindPoint pipelineBindPoint,
                            VkPipelineLayout layout, uint32_t firstSet,
                            uint32_t setCount,
                            const VkDescriptorSet *pDescriptorSets,
                            uint32_t dynamicOffsetCount,
                            const uint32_t *pDynamicOffsets)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   uint32_t dyn = 0;

   if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE)
      return;

   for (uint32_t i = 0; i < setCount; i++) {
      VK_FROM_HANDLE(fd4vk_descriptor_set, set, pDescriptorSets[i]);
      uint32_t s = firstSet + i;

      cmd->compute.sets[s] = set;
      memset(cmd->compute.dyn_offsets[s], 0,
             sizeof(cmd->compute.dyn_offsets[s]));
      for (uint32_t b = 0; set && b < set->layout->binding_count; b++) {
         const struct fd4vk_set_binding *sb = &set->layout->bindings[b];
         if (!fd4vk_is_dynamic(sb->type))
            continue;
         for (uint32_t e = 0; e < sb->count && dyn < dynamicOffsetCount; e++)
            cmd->compute.dyn_offsets[s][sb->first + e] = pDynamicOffsets[dyn++];
      }
   }
}

/* A4xx state that is not otherwise programmed, as fd4_emit_restore() */
static void
emit_restore(struct fd_ringbuffer *ring)
{
   OUT_PKT0(ring, REG_A4XX_RBBM_PERFCTR_CTL, 1);
   OUT_RING(ring, 0x00000001);
   OUT_PKT0(ring, REG_A4XX_GRAS_DEBUG_ECO_CONTROL, 1);
   OUT_RING(ring, 0x00000000);
   OUT_PKT0(ring, REG_A4XX_SP_MODE_CONTROL, 1);
   OUT_RING(ring, 0x0000001e);
   OUT_PKT0(ring, REG_A4XX_TPL1_TP_MODE_CONTROL, 1);
   OUT_RING(ring, 0x0000003a);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_0D01, 1);
   OUT_RING(ring, 0x00000001);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_0E42, 1);
   OUT_RING(ring, 0x00000000);
   OUT_PKT0(ring, REG_A4XX_UCHE_CACHE_WAYS_VFD, 1);
   OUT_RING(ring, 0x00000007);
   OUT_PKT0(ring, REG_A4XX_UCHE_CACHE_MODE_CONTROL, 1);
   OUT_RING(ring, 0x00000000);
   OUT_PKT0(ring, REG_A4XX_UCHE_INVALIDATE0, 2);
   OUT_RING(ring, 0x00000000);
   OUT_RING(ring, 0x00000012);
   OUT_PKT0(ring, REG_A4XX_HLSQ_MODE_CONTROL, 1);
   OUT_RING(ring, 0x00000003);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_0CC5, 1);
   OUT_RING(ring, 0x00000006);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_0CC6, 1);
   OUT_RING(ring, 0x00000000);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_0EC2, 1);
   OUT_RING(ring, 0x00040000);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_2001, 1);
   OUT_RING(ring, 0x00000000);
   OUT_PKT3(ring, CP_INVALIDATE_STATE, 1);
   OUT_RING(ring, 0x00001000);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_20EF, 1);
   OUT_RING(ring, 0x00000000);
   OUT_PKT0(ring, REG_A4XX_TPL1_TP_TEX_OFFSET, 1);
   OUT_RING(ring, 0x00000000);
   OUT_PKT0(ring, REG_A4XX_TPL1_TP_TEX_COUNT, 1);
   OUT_RING(ring, A4XX_TPL1_TP_TEX_COUNT_VS(16));
   OUT_PKT0(ring, REG_A4XX_TPL1_TP_FS_TEX_COUNT, 1);
   OUT_RING(ring, 16);
   OUT_PKT3(ring, CP_SET_DRAW_STATE, 2);
   OUT_RING(ring, CP_SET_DRAW_STATE__0_COUNT(0) |
                     CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                     CP_SET_DRAW_STATE__0_GROUP_ID(0));
   OUT_RING(ring, CP_SET_DRAW_STATE__1_ADDR_LO(0));
}

/* As cs_program_emit() in fd4_compute.c */
static void
emit_cs_program(struct fd_ringbuffer *ring, struct fd4vk_pipeline *pipeline)
{
   const struct ir3_shader_variant *v = pipeline->v;
   const struct ir3_info *i = &v->info;
   enum a3xx_threadsize thrsz = i->double_threadsize ? FOUR_QUADS : TWO_QUADS;

   OUT_PKT0(ring, REG_A4XX_SP_SP_CTRL_REG, 1);
   OUT_RING(ring, 0x00860010);

   OUT_PKT0(ring, REG_A4XX_HLSQ_CONTROL_0_REG, 1);
   OUT_RING(ring, A4XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(TWO_QUADS) |
                     A4XX_HLSQ_CONTROL_0_REG_SINGLECONTEXT | 0x000001a0);

   OUT_PKT0(ring, REG_A4XX_SP_CS_CTRL_REG0, 1);
   OUT_RING(ring, A4XX_SP_CS_CTRL_REG0_THREADSIZE(thrsz) |
                     A4XX_SP_CS_CTRL_REG0_SUPERTHREADMODE |
                     A4XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(i->max_half_reg + 1) |
                     A4XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(i->max_reg + 1));

   OUT_PKT0(ring, REG_A4XX_HLSQ_UPDATE_CONTROL, 1);
   OUT_RING(ring, 0x00000038);

   OUT_PKT0(ring, REG_A4XX_HLSQ_CS_CONTROL_REG, 1);
   OUT_RING(ring, A4XX_HLSQ_CS_CONTROL_REG_CONSTOBJECTOFFSET(0) |
                     A4XX_HLSQ_CS_CONTROL_REG_SHADEROBJOFFSET(0) |
                     A4XX_HLSQ_CS_CONTROL_REG_ENABLED |
                     A4XX_HLSQ_CS_CONTROL_REG_INSTRLENGTH(1) |
                     COND(v->has_ssbo, A4XX_HLSQ_CS_CONTROL_REG_SSBO_ENABLE) |
                     A4XX_HLSQ_CS_CONTROL_REG_CONSTLENGTH(v->constlen / 4));

   uint32_t dp = ir3_const_state(v)->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS]
                    .offset_vec4 * 4;
   uint32_t local_invocation_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   uint32_t work_group_id = dp + IR3_DP_CS(workgroup_id_x);
   uint32_t num_wg_id = dp + IR3_DP_CS(num_work_groups_x);
   uint32_t local_group_size_id = dp + IR3_DP_CS(local_group_size_x);
   uint32_t work_dim_id = dp + IR3_DP_CS(work_dim);
   uint32_t unused_id = dp + IR3_DP_CS(base_group_x);

   OUT_PKT0(ring, REG_A4XX_HLSQ_CL_CONTROL_0, 2);
   OUT_RING(ring, A4XX_HLSQ_CL_CONTROL_0_WGIDCONSTID(work_group_id) |
                     A4XX_HLSQ_CL_CONTROL_0_KERNELDIMCONSTID(work_dim_id) |
                     A4XX_HLSQ_CL_CONTROL_0_LOCALIDREGID(local_invocation_id));
   OUT_RING(ring, A4XX_HLSQ_CL_CONTROL_1_UNK0CONSTID(unused_id) |
                     A4XX_HLSQ_CL_CONTROL_1_WORKGROUPSIZECONSTID(local_group_size_id));

   OUT_PKT0(ring, REG_A4XX_HLSQ_CL_KERNEL_CONST, 1);
   OUT_RING(ring, A4XX_HLSQ_CL_KERNEL_CONST_UNK0CONSTID(unused_id) |
                     A4XX_HLSQ_CL_KERNEL_CONST_NUMWGCONSTID(num_wg_id));

   OUT_PKT0(ring, REG_A4XX_HLSQ_CL_WG_OFFSET, 1);
   OUT_RING(ring, A4XX_HLSQ_CL_WG_OFFSET_UNK0CONSTID(unused_id));

   OUT_PKT0(ring, REG_A4XX_HLSQ_MODE_CONTROL, 1);
   OUT_RING(ring, 0x00000003);

   OUT_PKT0(ring, REG_A4XX_HLSQ_UPDATE_CONTROL, 1);
   OUT_RING(ring, 0x00000000);

   OUT_PKT0(ring, REG_A4XX_SP_CS_OBJ_START, 1);
   OUT_RELOC(ring, pipeline->bo, 0, 0, 0);

   OUT_PKT0(ring, REG_A4XX_SP_CS_LENGTH_REG, 1);
   OUT_RING(ring, v->instrlen);

   /* Preload the instructions, as fd4_emit_shader() does */
   if (v->instrlen <= 32) {
      OUT_PKT3(ring, CP_LOAD_STATE4, 2);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                        CP_LOAD_STATE4_0_NUM_UNIT(v->instrlen));
      OUT_RELOC(ring, pipeline->bo, 0,
                CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER), 0);
   }
}

static void
emit_immediates(struct fd_ringbuffer *ring, const struct ir3_shader_variant *v)
{
   const struct ir3_const_state *cs = ir3_const_state(v);
   uint32_t base = cs->allocs.max_const_offset_vec4;
   int size = DIV_ROUND_UP(v->imm_state.count, 4);

   size = MIN2(size + base, v->constlen) - base;
   if (size <= 0)
      return;

   base *= 4;
   size *= 4;
   OUT_PKT3(ring, CP_LOAD_STATE4, 2 + size);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(base / 4) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                     CP_LOAD_STATE4_0_NUM_UNIT(size / 4));
   OUT_RING(ring, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   for (int i = 0; i < size; i++)
      OUT_RING(ring, i < (int)v->imm_state.count ? v->imm_state.values[i] : 0);
}

/* The bound buffers of one kind, in the pipeline's slot order */
static void
gather_buffers(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline *pipeline,
               bool ubo, struct fd4vk_descriptor *descs, uint32_t count)
{
   memset(descs, 0, count * sizeof(*descs));

   for (uint32_t s = 0; s < pipeline->set_count; s++) {
      struct fd4vk_descriptor_set *set = cmd->compute.sets[s];
      if (!set)
         continue;
      for (uint32_t b = 0; b < set->layout->binding_count; b++) {
         const struct fd4vk_set_binding *sb = &set->layout->bindings[b];
         if (ubo ? !fd4vk_is_ubo(sb->type) : !fd4vk_is_ssbo(sb->type))
            continue;
         for (uint32_t e = 0; e < sb->count; e++) {
            uint32_t slot = (ubo ? pipeline->ubo_base[s][b]
                                 : pipeline->slot_base[s][b]) + e;
            if (slot >= count)
               continue;
            descs[slot] = set->descs[sb->first + e];
            descs[slot].offset += cmd->compute.dyn_offsets[s][sb->first + e];
         }
      }
   }
}

static void
emit_const_direct(struct fd_ringbuffer *ring, uint32_t vec4, uint32_t dwords,
                  const uint32_t *data)
{
   OUT_PKT3(ring, CP_LOAD_STATE4, 2 + dwords);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(vec4) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                     CP_LOAD_STATE4_0_NUM_UNIT(dwords / 4));
   OUT_RING(ring, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   for (uint32_t i = 0; i < dwords; i++)
      OUT_RING(ring, data[i]);
}

/* Push constants, UBO pointers and the UBO ranges ir3 moved into the const
 * file, as ir3_emit_user_consts() and ir3_emit_ubos() */
static void
emit_consts(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
            struct fd4vk_pipeline *pipeline, const uint32_t *push)
{
   const struct ir3_shader_variant *v = pipeline->v;
   const struct ir3_const_state *cs = ir3_const_state(v);
   const struct ir3_ubo_analysis_state *state = &cs->ubo_state;
   struct fd4vk_descriptor ubos[64];
   uint32_t num_ubos = MIN2(cs->num_ubos, ARRAY_SIZE(ubos));

   if (pipeline->has_push &&
       ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                            v->constlen)) {
      uint32_t dwords = MIN2(FD4VK_MAX_PUSH_CONSTANTS / 4,
                             (v->constlen - pipeline->push_base_vec4) * 4);
      emit_const_direct(ring, pipeline->push_base_vec4, dwords, push);
   }

   gather_buffers(cmd, pipeline, true, ubos, num_ubos);
   if (cs->consts_ubo.idx >= 0 && cs->consts_ubo.idx < (int)num_ubos) {
      ubos[cs->consts_ubo.idx] = (struct fd4vk_descriptor) {
         .bo = pipeline->bo,
         .offset = v->info.constant_data_offset,
         .range = v->constant_data_size,
      };
   }

   for (uint32_t i = 0; i < state->num_enabled; i++) {
      const struct ir3_ubo_range *r = &state->range[i];
      uint32_t idx = r->ubo.block;
      if (idx >= num_ubos || !ubos[idx].bo || 16 * v->constlen <= r->offset)
         continue;

      uint32_t size = MIN2(r->end - r->start, 16 * v->constlen - r->offset);
      uint64_t src = ubos[idx].offset + r->start;
      /* Whole vec4 groups, without reading past the buffer object */
      size = MIN2(align(size, 64), (fd_bo_size(ubos[idx].bo) - src) & ~63u);
      if (!size)
         continue;

      OUT_PKT3(ring, CP_LOAD_STATE4, 2);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(r->offset / 16) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                        CP_LOAD_STATE4_0_NUM_UNIT(size / 16));
      OUT_RELOC(ring, ubos[idx].bo, src,
                CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS), 0);
   }

   if (num_ubos &&
       ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_UBO_PTRS,
                            v->constlen)) {
      uint32_t base = cs->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4;
      uint32_t anum = align(num_ubos, 4);

      OUT_PKT3(ring, CP_LOAD_STATE4, 2 + anum);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(base) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                        CP_LOAD_STATE4_0_NUM_UNIT(anum / 4));
      OUT_RING(ring, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                        CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      for (uint32_t i = 0; i < anum; i++) {
         if (i < num_ubos && ubos[i].bo)
            OUT_RELOC(ring, ubos[i].bo, ubos[i].offset, 0, 0);
         else
            OUT_RING(ring, 0);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                           const VkPushConstantsInfoKHR *pInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);

   if (pInfo->offset + pInfo->size > FD4VK_MAX_PUSH_CONSTANTS)
      return;
   memcpy((uint8_t *)cmd->compute.push + pInfo->offset, pInfo->pValues,
          pInfo->size);
}

/* As emit_ssbos() in fd4_emit.c */
static void
emit_ssbos(struct fd_ringbuffer *ring, uint32_t count,
           const struct fd4vk_descriptor *descs)
{
   if (!count)
      return;

   OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 4 * count);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SSBO) |
                     CP_LOAD_STATE4_0_NUM_UNIT(count));
   OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(0) |
                     CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   for (uint32_t i = 0; i < count; i++) {
      if (descs[i].bo)
         OUT_RELOC(ring, descs[i].bo, descs[i].offset, 0, 0);
      else
         OUT_RING(ring, 0);
      OUT_RING(ring, 0);
      OUT_RING(ring, 0);
      /* 32-bit elements: without CPP the SP addresses bytes */
      OUT_RING(ring, A4XX_SSBO_0_3_CPP(4));
   }

   OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 2 * count);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SSBO) |
                     CP_LOAD_STATE4_0_NUM_UNIT(count));
   OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(1) |
                     CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   for (uint32_t i = 0; i < count; i++) {
      uint32_t sz = descs[i].range / 4;
      OUT_RING(ring, A4XX_SSBO_1_0_CPP(4) | A4XX_SSBO_1_0_FMT(RB4_R32_UINT) |
                        A4XX_SSBO_1_0_WIDTH(sz));
      OUT_RING(ring, A4XX_SSBO_1_1_HEIGHT(sz >> 16));
   }
}

#define FD4VK_MAX_SSBOS 64

static void
emit_dispatch(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline *pipeline,
              const struct fd4vk_descriptor *ssbos, const uint32_t *push,
              uint32_t baseX, uint32_t baseY, uint32_t baseZ, uint32_t x,
              uint32_t y, uint32_t z)
{
   uint32_t ssbo_count = MIN2(pipeline->ssbo_count, FD4VK_MAX_SSBOS);
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(
      cmd, 640 + 4 * pipeline->v->imm_state.count + 6 * ssbo_count +
              4 * pipeline->ubo_count + 4 * IR3_MAX_UBO_PUSH_RANGES);
   if (!ring)
      return;

   if (!cmd->restored) {
      emit_restore(ring);
      cmd->restored = true;
   }

   emit_cs_program(ring, pipeline);

   OUT_PKT0(ring, REG_A4XX_TPL1_TP_FS_TEX_COUNT, 1);
   OUT_RING(ring, A4XX_TPL1_TP_FS_TEX_COUNT_CS(0));

   emit_ssbos(ring, ssbo_count, ssbos);
   emit_consts(cmd, ring, pipeline, push);
   emit_immediates(ring, pipeline->v);

   const uint32_t *ls = pipeline->local_size;
   OUT_PKT0(ring, REG_A4XX_HLSQ_CL_NDRANGE_0, 7);
   OUT_RING(ring, A4XX_HLSQ_CL_NDRANGE_0_KERNELDIM(3) |
                     A4XX_HLSQ_CL_NDRANGE_0_LOCALSIZEX(ls[0] - 1) |
                     A4XX_HLSQ_CL_NDRANGE_0_LOCALSIZEY(ls[1] - 1) |
                     A4XX_HLSQ_CL_NDRANGE_0_LOCALSIZEZ(ls[2] - 1));
   OUT_RING(ring, A4XX_HLSQ_CL_NDRANGE_1_SIZE_X(ls[0] * x));
   OUT_RING(ring, ls[0] * baseX);
   OUT_RING(ring, A4XX_HLSQ_CL_NDRANGE_3_SIZE_Y(ls[1] * y));
   OUT_RING(ring, ls[1] * baseY);
   OUT_RING(ring, A4XX_HLSQ_CL_NDRANGE_5_SIZE_Z(ls[2] * z));
   OUT_RING(ring, ls[2] * baseZ);

   OUT_PKT3(ring, CP_EXEC_CS, 4);
   OUT_RING(ring, 0x00000000);
   OUT_RING(ring, CP_EXEC_CS_1_NGROUPS_X(x));
   OUT_RING(ring, CP_EXEC_CS_2_NGROUPS_Y(y));
   OUT_RING(ring, CP_EXEC_CS_3_NGROUPS_Z(z));
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseX,
                      uint32_t baseY, uint32_t baseZ, uint32_t x, uint32_t y,
                      uint32_t z)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   struct fd4vk_pipeline *pipeline = cmd->compute.pipeline;
   struct fd4vk_descriptor ssbos[FD4VK_MAX_SSBOS];

   if (!pipeline || !x || !y || !z)
      return;

   gather_buffers(cmd, pipeline, false, ssbos,
                  MIN2(pipeline->ssbo_count, FD4VK_MAX_SSBOS));
   emit_dispatch(cmd, pipeline, ssbos, cmd->compute.push, baseX, baseY, baseZ,
                 x, y, z);
}

/* Internal pipelines */

static VkResult
meta_init_locked(struct fd4vk_device *device)
{
   VkDevice _device = fd4vk_device_to_handle(device);
   VkResult result;

   if (device->copy_pipeline)
      return VK_SUCCESS;

   const VkDescriptorSetLayoutBinding bindings[2] = {
      { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
      { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
   };
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = bindings,
   };
   result = fd4vk_CreateDescriptorSetLayout(_device, &dslci, NULL,
                                            &device->meta_set_layout);
   if (result != VK_SUCCESS)
      return result;

   const VkPushConstantRange range = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &device->meta_set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   result = device->vk.dispatch_table.CreatePipelineLayout(
      _device, &plci, NULL, &device->meta_layout);
   if (result != VK_SUCCESS)
      return result;

   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(fd4vk_copy_spv),
      .pCode = fd4vk_copy_spv,
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &smci,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = device->meta_layout,
   };
   return fd4vk_CreateComputePipelines(_device, VK_NULL_HANDLE, 1, &cpci, NULL,
                                       &device->copy_pipeline);
}

static struct fd4vk_pipeline *
meta_copy_pipeline(struct fd4vk_device *device)
{
   simple_mtx_lock(&device->meta_lock);
   VkResult result = meta_init_locked(device);
   simple_mtx_unlock(&device->meta_lock);
   return result == VK_SUCCESS ? fd4vk_pipeline_from_handle(device->copy_pipeline)
                               : NULL;
}

void
fd4vk_meta_finish(struct fd4vk_device *device)
{
   VkDevice _device = fd4vk_device_to_handle(device);

   fd4vk_DestroyPipeline(_device, device->copy_pipeline, NULL);
   if (device->meta_layout)
      device->vk.dispatch_table.DestroyPipelineLayout(_device,
                                                      device->meta_layout, NULL);
   if (device->meta_set_layout)
      vk_descriptor_set_layout_unref(
         &device->vk, vk_descriptor_set_layout_from_handle(device->meta_set_layout));
}

/* Copy @size bytes between buffer objects with the copy shader */
static void
meta_copy(struct fd4vk_cmd_buffer *cmd, struct fd_bo *src_bo, uint64_t src,
          struct fd_bo *dst_bo, uint64_t dst, uint64_t size)
{
   struct fd4vk_pipeline *pipeline = meta_copy_pipeline(cmd->device);
   /* Dwords per dispatch: 65535 groups of 64 */
   const uint64_t chunk = 65535ull * 64 * 4;

   if (!pipeline) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   while (size) {
      uint32_t n = MIN2(size, chunk);
      uint32_t src_rem = src & 63, dst_rem = dst & 63;
      struct fd4vk_descriptor ssbos[2] = {
         { src_bo, src - src_rem, align(src_rem + n, 4) + 4 },
         { dst_bo, dst - dst_rem, align(dst_rem + n, 4) + 4 },
      };
      uint32_t push[4] = { src_rem, dst_rem, n, 0 };
      uint32_t dwords = DIV_ROUND_UP(dst_rem + n, 4) - dst_rem / 4;

      emit_dispatch(cmd, pipeline, ssbos, push, 0, 0, 0,
                    DIV_ROUND_UP(dwords, 64), 1, 1);

      src += n;
      dst += n;
      size -= n;
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                     const VkCopyBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, src, pInfo->srcBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, dst, pInfo->dstBuffer);

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferCopy2 *r = &pInfo->pRegions[i];
      meta_copy(cmd, src->mem->bo, src->offset + r->srcOffset, dst->mem->bo,
                dst->offset + r->dstOffset, r->size);
   }
}

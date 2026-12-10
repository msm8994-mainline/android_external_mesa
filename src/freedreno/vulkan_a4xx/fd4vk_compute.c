/*
 * Copyright © 2026 davigamer987
 * SPDX-License-Identifier: MIT
 *
 * Vulkan driver for Adreno 4xx: buffer descriptors and compute
 * pipelines (SPIR-V -> NIR -> ir3), dispatched as the A4xx GL driver does
 * (fd4_compute.c).
 */

#include "fd4vk_private.h"
#include "drm/freedreno_priv.h"

#include "util/format/u_format.h"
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
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_ycbcr_conversion.h"

#include "fd4vk_copy_spv.h"
#include "fd4vk_fill_spv.h"
#include "fd4vk_qresolve_spv.h"

#include "a4xx/fd4_format.h"

/* Descriptor set layouts: uniform and storage buffers */

struct fd4vk_set_binding {
   VkDescriptorType type;
   uint32_t count;
   uint32_t first; /* index of its first descriptor in the set */
   struct fd4vk_sampler **immutable; /* or NULL */
   /* Inline uniform blocks: one UBO descriptor over this many bytes of the
    * set's inline data, at inline_offset */
   uint32_t inline_size, inline_offset;
};

struct fd4vk_set_layout {
   struct vk_descriptor_set_layout vk;
   uint32_t binding_count;
   uint32_t descriptor_count;
   uint32_t inline_size; /* bytes of inline uniform block data */
   struct fd4vk_set_binding bindings[];
};

struct fd4vk_descriptor {
   struct fd_bo *bo;
   uint32_t offset;
   uint32_t range;
   struct fd4vk_image_view *iview;
   struct fd4vk_buffer_view *bview;
   struct fd4vk_sampler *sampler;
   uint32_t plane; /* of iview, for the bound textures of a pipeline */
};

struct fd4vk_descriptor_set {
   struct vk_object_base base;
   struct list_head link; /* in its pool */
   struct fd4vk_set_layout *layout;
   /* inline uniform block data, read by shaders as UBOs */
   struct fd_bo *inline_bo;
   uint8_t *inline_map;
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
   /* The bindings of each set in the pipeline layout */
   uint32_t binding_count[MESA_VK_MAX_DESCRIPTOR_SETS];
   VkDescriptorType binding_type[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint32_t binding_elems[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   /* UBO index of each (set, binding), likewise */
   uint32_t ubo_base[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint32_t ubo_count;
   /* Texture, sampler and storage image indices, likewise; Y'CbCr
    * bindings take a texture per plane and element (element e, plane p:
    * tex_base + e * tex_planes + p) */
   uint32_t tex_base[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint8_t tex_planes[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint32_t samp_base[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint32_t img_base[MESA_VK_MAX_DESCRIPTOR_SETS][32];
   uint32_t tex_count, samp_count, img_count;
   bool uses_tg4;
   /* sample rate shading forced by minSampleShading */
   bool per_sample;
   uint32_t raster_samples;
   bool alpha_to_coverage;
   /* VS + FS consts past the 512 vec4 const file: variants with
    * ir3's safe constlen (256 each) */
   bool safe_constlen;
   uint32_t set_count;
   /* First const register (vec4) of the push constants */
   uint32_t push_base_vec4, push_size_vec4;
   bool has_push;
   /* the VS stores to memory: not run again for binning */
   bool vs_writes_memory;

   /* Graphics */
   bool is_graphics;
   /* viewMask the pipeline renders with */
   uint32_t view_mask;
   struct ir3_shader *vs_shader, *fs_shader;
   struct ir3_shader_variant *vs, *fs;
   struct vk_dynamic_graphics_state dyn;
   struct vk_vertex_input_state vi;
   struct vk_sample_locations_state sl;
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
          type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
}

static bool
fd4vk_is_texture(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

static bool
fd4vk_is_sampler(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

static bool
fd4vk_is_image(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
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

   uint32_t immutable_count = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      if (fd4vk_is_sampler(b->descriptorType) && b->pImmutableSamplers)
         immutable_count += b->descriptorCount;
   }

   size_t size = sizeof(struct fd4vk_set_layout) +
                 n * sizeof(struct fd4vk_set_binding);
   struct fd4vk_set_layout *layout = vk_descriptor_set_layout_zalloc(
      &device->vk, size + immutable_count * sizeof(struct fd4vk_sampler *),
      pCreateInfo);
   if (!layout)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct fd4vk_sampler **immutable =
      (struct fd4vk_sampler **)((uint8_t *)layout + size);
   layout->binding_count = n;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      layout->bindings[b->binding].type = b->descriptorType;
      layout->bindings[b->binding].count = b->descriptorCount;
      if (b->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         /* descriptorCount is the block's size in bytes */
         layout->bindings[b->binding].count = 1;
         layout->bindings[b->binding].inline_size = b->descriptorCount;
      }
      if (fd4vk_is_sampler(b->descriptorType) && b->pImmutableSamplers) {
         layout->bindings[b->binding].immutable = immutable;
         for (uint32_t j = 0; j < b->descriptorCount; j++)
            *immutable++ = fd4vk_sampler_from_handle(b->pImmutableSamplers[j]);
      }
   }
   for (uint32_t i = 0; i < n; i++) {
      layout->bindings[i].first = layout->descriptor_count;
      layout->descriptor_count += layout->bindings[i].count;
      if (layout->bindings[i].inline_size) {
         /* UBO offsets are 64-byte aligned */
         layout->bindings[i].inline_offset = align(layout->inline_size, 64);
         layout->inline_size = layout->bindings[i].inline_offset +
                               layout->bindings[i].inline_size;
      }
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
      ok &= pCreateInfo->pBindings[i].binding < 32;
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
   if (set->inline_bo)
      fd_bo_del(set->inline_bo);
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
      if (layout->inline_size) {
         set->inline_bo = fd_bo_new(device->dev, align(layout->inline_size, 4096),
                                    FD_BO_HINT_BUFFER, "vk inline uniforms");
         set->inline_map = set->inline_bo ? fd_bo_map(set->inline_bo) : NULL;
         if (!set->inline_map) {
            pDescriptorSets[i] = fd4vk_descriptor_set_to_handle(set);
            for (uint32_t j = 0; j <= i; j++) {
               VK_FROM_HANDLE(fd4vk_descriptor_set, s, pDescriptorSets[j]);
               fd4vk_set_free(device, s);
               pDescriptorSets[j] = VK_NULL_HANDLE;
            }
            return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
         memset(set->inline_map, 0, layout->inline_size);
         for (uint32_t b = 0; b < layout->binding_count; b++) {
            const struct fd4vk_set_binding *sb = &layout->bindings[b];
            if (!sb->inline_size)
               continue;
            set->descs[sb->first] = (struct fd4vk_descriptor) {
               .bo = set->inline_bo,
               .offset = sb->inline_offset,
               .range = sb->inline_size,
            };
         }
      }
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         const struct fd4vk_set_binding *sb = &layout->bindings[b];
         for (uint32_t e = 0; sb->immutable && e < sb->count; e++)
            set->descs[sb->first + e].sampler = sb->immutable[e];
      }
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

      /* Inline uniform blocks: dstArrayElement and descriptorCount are a
       * byte offset and size in the block */
      if (w->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         const VkWriteDescriptorSetInlineUniformBlock *iub =
            vk_find_struct_const(w->pNext, WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         const struct fd4vk_set_binding *sb = &set->layout->bindings[binding];
         if (iub && set->inline_map)
            memcpy(set->inline_map + sb->inline_offset + elem, iub->pData,
                   w->descriptorCount);
         continue;
      }

      for (uint32_t j = 0; j < w->descriptorCount; j++) {
         /* Overflow into the following bindings, as the spec allows */
         while (elem >= set->layout->bindings[binding].count) {
            elem -= set->layout->bindings[binding].count;
            binding++;
         }
         const struct fd4vk_set_binding *sb = &set->layout->bindings[binding];
         struct fd4vk_descriptor *d = &set->descs[sb->first + elem];

         switch (w->descriptorType) {
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            const VkDescriptorBufferInfo *bi = &w->pBufferInfo[j];
            VK_FROM_HANDLE(fd4vk_buffer, buffer, bi->buffer);
            d->bo = buffer ? buffer->mem->bo : NULL;
            d->offset = buffer ? buffer->offset + bi->offset : 0;
            d->range = buffer ? vk_buffer_range(&buffer->vk, bi->offset,
                                                bi->range) : 0;
            break;
         }
         case VK_DESCRIPTOR_TYPE_SAMPLER:
            if (!sb->immutable)
               d->sampler = fd4vk_sampler_from_handle(w->pImageInfo[j].sampler);
            break;
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            if (!sb->immutable)
               d->sampler = fd4vk_sampler_from_handle(w->pImageInfo[j].sampler);
            d->iview = fd4vk_image_view_from_handle(w->pImageInfo[j].imageView);
            break;
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            d->iview = fd4vk_image_view_from_handle(w->pImageInfo[j].imageView);
            break;
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            d->bview = fd4vk_buffer_view_from_handle(w->pTexelBufferView[j]);
            break;
         default:
            break;
         }
         elem++;
      }
   }

   for (uint32_t i = 0; i < copyCount; i++) {
      const VkCopyDescriptorSet *c = &pCopies[i];
      {
         VK_FROM_HANDLE(fd4vk_descriptor_set, src, c->srcSet);
         VK_FROM_HANDLE(fd4vk_descriptor_set, dst, c->dstSet);
         const struct fd4vk_set_binding *ss = &src->layout->bindings[c->srcBinding];
         const struct fd4vk_set_binding *ds = &dst->layout->bindings[c->dstBinding];
         if (ss->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
            /* byte offsets and size */
            if (src->inline_map && dst->inline_map)
               memcpy(dst->inline_map + ds->inline_offset + c->dstArrayElement,
                      src->inline_map + ss->inline_offset + c->srcArrayElement,
                      c->descriptorCount);
            continue;
         }
      }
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

VKAPI_ATTR void VKAPI_CALL
fd4vk_UpdateDescriptorSetWithTemplate(VkDevice _device,
                                      VkDescriptorSet descriptorSet,
                                      VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                      const void *pData)
{
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *e = &templ->entries[i];

      if (e->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         /* array_element and array_count are a byte offset and size */
         const VkWriteDescriptorSetInlineUniformBlock iub = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
            .dataSize = e->array_count,
            .pData = (const char *)pData + e->offset,
         };
         const VkWriteDescriptorSet w = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = &iub,
            .dstSet = descriptorSet,
            .dstBinding = e->binding,
            .dstArrayElement = e->array_element,
            .descriptorCount = e->array_count,
            .descriptorType = e->type,
         };
         fd4vk_UpdateDescriptorSets(_device, 1, &w, 0, NULL);
         continue;
      }

      for (uint32_t j = 0; j < e->array_count; j++) {
         const void *p = (const char *)pData + e->offset + j * e->stride;
         VkWriteDescriptorSet w = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = descriptorSet,
            .dstBinding = e->binding,
            .dstArrayElement = e->array_element + j,
            .descriptorCount = 1,
            .descriptorType = e->type,
            .pImageInfo = p,
            .pBufferInfo = p,
            .pTexelBufferView = p,
         };
         fd4vk_UpdateDescriptorSets(_device, 1, &w, 0, NULL);
      }
   }
}

/* SPIR-V to ir3 */

struct lower_desc_state {
   struct fd4vk_pipeline *pipeline;
};

/* Texture and sampler derefs -> flat indices (+ offsets when indirect) */
static nir_def *
deref_index(nir_builder *b, nir_deref_instr *deref, const uint32_t (*base)[32],
            uint32_t *index)
{
   nir_def *offset = NULL;

   if (deref->deref_type == nir_deref_type_array) {
      if (nir_src_is_const(deref->arr.index))
         *index += nir_src_as_uint(deref->arr.index);
      else
         offset = deref->arr.index.ssa;
      deref = nir_deref_instr_parent(deref);
   }
   nir_variable *var = nir_deref_instr_get_variable(deref);
   *index += base[var->data.descriptor_set][var->data.binding];
   return offset;
}

static bool
lower_tex_deref(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct fd4vk_pipeline *pipeline = data;
   bool progress = false;

   b->cursor = nir_before_instr(&tex->instr);

   int idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[idx].src);
      nir_variable *var = nir_deref_instr_get_variable(deref);
      uint32_t planes =
         pipeline->tex_planes[var->data.descriptor_set][var->data.binding];
      uint32_t index = pipeline->tex_base[var->data.descriptor_set]
                                         [var->data.binding];
      nir_def *offset = NULL;
      if (deref->deref_type == nir_deref_type_array) {
         if (nir_src_is_const(deref->arr.index))
            index += nir_src_as_uint(deref->arr.index) * planes;
         else
            offset = nir_imul_imm(b, deref->arr.index.ssa, planes);
      }
      int p = nir_tex_instr_src_index(tex, nir_tex_src_plane);
      if (p >= 0) {
         index += nir_src_as_uint(tex->src[p].src);
         nir_tex_instr_remove_src(tex, p);
         idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      }
      nir_tex_instr_remove_src(tex, idx);
      tex->texture_index = index;
      if (offset)
         nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, offset);
      progress = true;
   }

   idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (idx >= 0) {
      uint32_t index = 0;
      nir_def *offset = deref_index(
         b, nir_src_as_deref(tex->src[idx].src), pipeline->samp_base, &index);
      nir_tex_instr_remove_src(tex, idx);
      tex->sampler_index = index;
      if (offset)
         nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset, offset);
      progress = true;
   }

   if (tex->op == nir_texop_tg4)
      pipeline->uses_tg4 = true;

   return progress;
}

/* Atomic and coherent image loads (the memory model's OpAtomicLoad and
 * coherent reads of an image): A4xx reads images through the texture cache,
 * which a loop polling a value other invocations write never sees change.
 * Read 32-bit integer texels through the atomic unit instead: an atomic add
 * of 0 returns the current value. */
bool
fd4vk_lower_image_atomic_load(nir_builder *b, nir_intrinsic_instr *intr,
                              void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_load ||
       !(nir_intrinsic_access(intr) &
         (ACCESS_ATOMIC | ACCESS_COHERENT | ACCESS_VOLATILE)))
      return false;
   nir_alu_type type = nir_intrinsic_dest_type(intr);
   if (nir_alu_type_get_base_type(type) == nir_type_float ||
       intr->def.bit_size != 32)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = nir_image_deref_atomic(
      b, 32, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
      nir_imm_int(b, 0),
      .image_dim = nir_intrinsic_image_dim(intr),
      .image_array = nir_intrinsic_image_array(intr),
      .format = nir_intrinsic_format(intr),
      .access = nir_intrinsic_access(intr),
      .atomic_op = nir_atomic_op_iadd);
   nir_def *comps[4] = { v, nir_imm_int(b, 0), nir_imm_int(b, 0), nir_imm_int(b, 1) };
   nir_def_replace(&intr->def, nir_vec(b, comps, intr->def.num_components));
   return true;
}

/* gl_DeviceIndex: one GPU, always 0. Lowered before nir_lower_system_values,
 * which does not handle it */
static bool
lower_device_index(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
   if (!var || var->data.mode != nir_var_system_value ||
       var->data.location != SYSTEM_VALUE_DEVICE_INDEX)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
   return true;
}

/* Multisampled images are stored with the 4 samples of a pixel side by
 * side, and their texture descriptors are 4x as wide: sample s of (x, y)
 * is texel (4x + s, y). */
/* Gathers the texture unit cannot offset itself: it takes only an
 * immediate offset in -8..7, so other offsets (non-constant ones, and the
 * wider gather offset range) are moved into the coordinate in texels of the
 * base level. ConstOffsets are split into four gathers first. */
bool
fd4vk_dynamic_gather_offset(const nir_instr *instr, const void *data)
{
   const nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tg4)
      return false;
   int i = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (i < 0)
      return false;
   if (!nir_src_is_const(tex->src[i].src))
      return true;
   for (unsigned c = 0; c < nir_src_num_components(tex->src[i].src); c++) {
      int64_t o = nir_src_comp_as_int(tex->src[i].src, c);
      if (o < -8 || o > 7)
         return true;
   }
   return false;
}

void
fd4vk_lower_gather_offsets(nir_shader *nir)
{
   const nir_lower_tex_options split = { .lower_tg4_offsets = true };
   const nir_lower_tex_options offsets = {
      .lower_offset_filter = fd4vk_dynamic_gather_offset,
   };
   NIR_PASS(_, nir, nir_lower_tex, &split);
   NIR_PASS(_, nir, nir_lower_tex, &offsets);
}

static bool
lower_tex_ms(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_MS &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   switch (tex->op) {
   case nir_texop_txf_ms: {
      int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      int m = nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
      nir_def *coord = tex->src[c].src.ssa;
      nir_def *sample = m >= 0 ? tex->src[m].src.ssa : nir_imm_int(b, 0);
      nir_def *x = nir_iadd(b, nir_imul_imm(b, nir_channel(b, coord, 0), 4),
                            sample);
      nir_def *comps[3] = { x, NULL, NULL };
      for (unsigned i = 1; i < coord->num_components; i++)
         comps[i] = nir_channel(b, coord, i);
      nir_src_rewrite(&tex->src[c].src, nir_vec(b, comps, coord->num_components));
      if (m >= 0)
         nir_tex_instr_remove_src(tex, m);
      if (nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0)
         nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_int(b, 0));
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      return true;
   }
   case nir_texop_txs: {
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      if (nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0)
         nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_int(b, 0));
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *size = &tex->def;
      nir_def *comps[3] = { nir_ushr_imm(b, nir_channel(b, size, 0), 2), NULL, NULL };
      for (unsigned i = 1; i < size->num_components; i++)
         comps[i] = nir_channel(b, size, i);
      nir_def *fixed = nir_vec(b, comps, size->num_components);
      nir_def_rewrite_uses_after(size, fixed);
      return true;
   }
   case nir_texop_texture_samples:
      nir_def_replace(&tex->def, nir_imm_int(b, 4));
      return true;
   case nir_texop_samples_identical:
      nir_def_replace(&tex->def, nir_imm_false(b));
      return true;
   default:
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      return true;
   }
}

static bool
lower_image_deref(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct fd4vk_pipeline *pipeline = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   uint32_t index = 0;
   nir_def *offset = deref_index(b, nir_src_as_deref(intr->src[0]),
                                 pipeline->img_base, &index);
   nir_def *def = nir_imm_int(b, index);
   if (offset)
      def = nir_iadd(b, def, offset);
   nir_rewrite_image_intrinsic(intr, def, false);

   /* 1D images are laid out as 2D images one texel high: address them as
    * such (layer in z), as the 1D paths miss the layer stride and the first
    * texel through ISAM */
   if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_1D &&
       intr->intrinsic != nir_intrinsic_image_size &&
       intr->intrinsic != nir_intrinsic_image_samples) {
      bool array = nir_intrinsic_image_array(intr);
      nir_def *c = intr->src[1].ssa;
      nir_def *zero = nir_imm_intN_t(b, 0, c->bit_size);
      nir_def *nc = nir_vec4(b, nir_channel(b, c, 0), zero,
                             array ? nir_channel(b, c, 1) : zero, zero);
      nir_src_rewrite(&intr->src[1], nc);
      nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
   }

   /* A4XX LDGB only reads single component 32-bit images: load the other
    * formats through the texture unit (ISAM), which converts. */
   if (intr->intrinsic == nir_intrinsic_image_load) {
      enum pipe_format f = nir_intrinsic_format(intr);
      if (f != PIPE_FORMAT_R32_UINT && f != PIPE_FORMAT_R32_SINT &&
          f != PIPE_FORMAT_R32_FLOAT && f != PIPE_FORMAT_NONE)
         nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) |
                                           ACCESS_CAN_REORDER);
   }
   return true;
}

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

/* Private memory for a variant that spills, as the blob sizes it
 * (A4xContext::ValidateComputeShaderPrivateMem): per fiber in 512-byte
 * steps, up to 1024 fibers per SP, the hardware stack after them, and 4
 * SPs; SP_xS_PVT_MEM_PARAM holds the per-fiber size >> 9, the per-SP size
 * >> 11 (where the stack starts) and the stack size */
static bool
fd4vk_pvt_reserve(struct fd4vk_device *device, const struct ir3_shader_variant *v)
{
   unsigned stage = v->type == MESA_SHADER_VERTEX ? 0 :
                    v->type == MESA_SHADER_FRAGMENT ? 1 : 2;
   uint32_t per_fiber = align(v->pvtmem_size, 512);
   if (!per_fiber)
      return true;

   simple_mtx_lock(&device->pvt_lock);
   struct fd4vk_pvt *pvt = &device->pvt[stage];
   bool ok = true;
   if (per_fiber > pvt->per_fiber) {
      const uint32_t fibers = 1024, sps = 4, stack = 8;
      uint32_t per_sp = per_fiber * fibers;
      uint32_t stride = align(per_sp + (stack << 8), 4096);
      struct fd_bo *bo = fd_bo_new(device->dev, stride * sps, 0, "vk pvtmem");
      if (bo) {
         if (pvt->bo)
            util_dynarray_append(&device->pvt_old, struct fd_bo *, pvt->bo);
         pvt->bo = bo;
         pvt->per_fiber = per_fiber;
         pvt->param = (per_fiber >> 9) | ((per_sp >> 11) << 8) | (stack << 24);
         pvt->size = stride >> 12;
      } else {
         ok = false;
      }
   }
   simple_mtx_unlock(&device->pvt_lock);
   return ok;
}

/* Put a variant's binary in a buffer object (v->bo), once */
static bool
fd4vk_variant_upload(struct fd4vk_device *device, struct ir3_shader_variant *v)
{
   if (v->bo)
      return true;
   if (!fd4vk_pvt_reserve(device, v))
      return false;
   /* Slack after the constant data: const loads go in groups of 4 vec4s,
    * and reading them straight from here needs no copy */
   const uint32_t slack = 1024;
   /* Sizes in 256-byte steps keep every binary 256-byte aligned */
   uint32_t size = align(v->info.size + slack, 256);
   struct fd_bo *bo = NULL;
   if (size < FD_BO_HEAP_BLOCK_SIZE)
      bo = fd_bo_heap_alloc(device->shader_heap, size, FD_BO_GPUREADONLY);
   if (!bo)
      bo = fd_bo_new(device->dev, size, FD_BO_GPUREADONLY, "vk shader");
   if (!bo)
      return false;
   memcpy(fd_bo_map(bo), v->bin, v->info.size);
   memset((char *)fd_bo_map(bo) + v->info.size, 0, slack);
   v->bo = bo;
   return true;
}

/* Subgroups are one invocation wide */
static bool
lower_subgroup_trivial(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def *repl = NULL;

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      repl = nir_imm_int(b, 1);
      break;
   case nir_intrinsic_load_subgroup_invocation:
      repl = nir_imm_int(b, 0);
      break;
   case nir_intrinsic_elect:
      repl = nir_imm_true(b);
      break;
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_le_mask:
      repl = nir_imm_ivec4(b, 1, 0, 0, 0);
      break;
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
      repl = nir_imm_ivec4(b, 0, 0, 0, 0);
      break;
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
      repl = intr->src[0].ssa;
      break;
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq:
      repl = nir_imm_true(b);
      break;
   case nir_intrinsic_ballot: {
      nir_def *bit = nir_b2i32(b, intr->src[0].ssa);
      nir_def *zero = nir_imm_int(b, 0);
      repl = intr->def.num_components == 4 ? nir_vec4(b, bit, zero, zero, zero)
                                           : nir_u2uN(b, bit, intr->def.bit_size);
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&intr->def, repl);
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

/* The Y'CbCr conversion of an immutable sampler, or NULL */
static const struct vk_ycbcr_conversion_state *
fd4vk_sampler_ycbcr(const struct fd4vk_sampler *sampler)
{
   return sampler ? sampler->ycbcr : NULL;
}

/* Textures per element of a binding: one per plane of the formats its
 * immutable samplers convert */
static uint32_t
fd4vk_binding_planes(const struct fd4vk_set_binding *sb)
{
   uint32_t planes = 1;
   if (sb->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || !sb->immutable)
      return 1;
   for (uint32_t e = 0; e < sb->count; e++) {
      const struct vk_ycbcr_conversion_state *c =
         fd4vk_sampler_ycbcr(sb->immutable[e]);
      if (c)
         planes = MAX2(planes, vk_format_get_plane_count(c->format));
   }
   return planes;
}

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr(const void *data, uint32_t set, uint32_t binding,
             uint32_t array_index)
{
   const struct vk_pipeline_layout *layout = data;
   if (set >= layout->set_count || !layout->set_layouts[set])
      return NULL;
   const struct fd4vk_set_layout *sl = container_of(
      layout->set_layouts[set], struct fd4vk_set_layout, vk);
   if (binding >= sl->binding_count)
      return NULL;
   const struct fd4vk_set_binding *sb = &sl->bindings[binding];
   if (sb->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
       !sb->immutable || array_index >= sb->count)
      return NULL;
   return fd4vk_sampler_ycbcr(sb->immutable[array_index]);
}

/* Descriptor numbering and push constants of a pipeline layout */
static void
pipeline_layout_init(struct fd4vk_pipeline *pipeline,
                     struct vk_pipeline_layout *layout,
                     struct ir3_compiler *compiler,
                     struct ir3_shader_options *options)
{
   /* SSBO slots and UBO indices: the buffers of each set in order */
   uint32_t slot = 0, ubo = 0, tex = 0, samp = 0, img = 0;
   pipeline->set_count = layout->set_count;
   for (uint32_t s = 0; s < layout->set_count; s++) {
      struct fd4vk_set_layout *sl = container_of(
         layout->set_layouts[s], struct fd4vk_set_layout, vk);
      pipeline->binding_count[s] = 0;
      if (!layout->set_layouts[s])
         continue;
      pipeline->binding_count[s] = sl->binding_count;
      for (uint32_t b = 0; b < sl->binding_count; b++) {
         VkDescriptorType type = sl->bindings[b].type;
         uint32_t count = sl->bindings[b].count;
         pipeline->binding_type[s][b] = type;
         pipeline->binding_elems[s][b] = count;
         pipeline->slot_base[s][b] = slot;
         pipeline->ubo_base[s][b] = ubo;
         pipeline->tex_base[s][b] = tex;
         pipeline->tex_planes[s][b] = fd4vk_binding_planes(&sl->bindings[b]);
         pipeline->samp_base[s][b] = samp;
         pipeline->img_base[s][b] = img;
         if (fd4vk_is_ssbo(type))
            slot += count;
         else if (fd4vk_is_ubo(type))
            ubo += count;
         if (fd4vk_is_texture(type))
            tex += count * pipeline->tex_planes[s][b];
         if (fd4vk_is_sampler(type))
            samp += count;
         if (fd4vk_is_image(type))
            img += count;
      }
   }
   pipeline->ssbo_count = slot;
   pipeline->ubo_count = ubo;
   pipeline->tex_count = tex;
   pipeline->samp_count = samp;
   pipeline->img_count = img;

   uint32_t push_size = 0;
   for (uint32_t r = 0; r < layout->push_range_count; r++)
      push_size = MAX2(push_size, layout->push_ranges[r].offset +
                                     layout->push_ranges[r].size);
   pipeline->has_push = push_size > 0;

   *options = (struct ir3_shader_options) {
      .api_wavesize = IR3_SINGLE_OR_DOUBLE,
      .real_wavesize = IR3_SINGLE_OR_DOUBLE,
   };
   /* Graphics: the view index lives at c0.x, loaded per view by the tile
    * code (A4xx has no multiview of its own) */
   if (pipeline->is_graphics)
      ir3_const_alloc(&options->const_allocs, IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET,
                      compiler->const_upload_unit, compiler->const_upload_unit);
   if (pipeline->has_push) {
      ir3_const_alloc(&options->const_allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                      align(DIV_ROUND_UP(push_size, 16),
                            compiler->const_upload_unit),
                      compiler->const_upload_unit);
      pipeline->push_base_vec4 =
         options->const_allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4;
      pipeline->push_size_vec4 =
         options->const_allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].size_vec4;
   }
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
   VkResult result = VK_SUCCESS, compile_required = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   for (uint32_t i = 0; i < count; i++) {
      const VkComputePipelineCreateInfo *ci = &pCreateInfos[i];
      VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);
      /* pipelineCreationCacheControl: without a pipeline cache every
       * pipeline needs compiling */
      if (ci->flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         compile_required = VK_PIPELINE_COMPILE_REQUIRED;
         if (ci->flags & VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT)
            break;
         continue;
      }

      struct fd4vk_pipeline *pipeline =
         vk_object_zalloc(&device->vk, pAllocator, sizeof(*pipeline),
                          VK_OBJECT_TYPE_PIPELINE);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }

      struct ir3_shader_options options;
      pipeline_layout_init(pipeline, layout, compiler, &options);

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

      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               shared_var_info);
      if (nir->info.zero_initialize_shared_memory && nir->info.shared_size) {
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory,
                  align(nir->info.shared_size, 16), 16);
      }
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, fd4vk_lower_image_atomic_load,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_device_index,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_subgroup_trivial,
               nir_metadata_control_flow, NULL);
      /* Before the descriptor lowering, for the UBO load ranges (as for
       * graphics) */
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_ssbo | nir_var_mem_ubo,
               nir_address_format_32bit_index_offset);
      /* PhysicalStorageBuffer pointers (bufferDeviceAddress) */
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_descriptor_intrin,
               nir_metadata_control_flow, pipeline);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_constant,
               nir_metadata_control_flow, pipeline);
      NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr, layout);
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex_deref,
               nir_metadata_control_flow, pipeline);
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex_ms,
               nir_metadata_control_flow, NULL);
      fd4vk_lower_gather_offsets(nir);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_image_deref,
               nir_metadata_control_flow, pipeline);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_uniform | nir_var_image, NULL);
      nir->info.num_ubos = pipeline->ubo_count;
      nir->info.num_ssbos = pipeline->ssbo_count;
      nir->info.num_textures = pipeline->tex_count;
      nir->info.num_images = pipeline->img_count;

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

      if (!fd4vk_variant_upload(device, pipeline->v)) {
         ir3_shader_destroy(pipeline->shader);
         vk_object_free(&device->vk, pAllocator, pipeline);
         result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         break;
      }

      pPipelines[i] = fd4vk_pipeline_to_handle(pipeline);
   }

   return result != VK_SUCCESS ? result : compile_required;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_DestroyPipeline(VkDevice _device, VkPipeline _pipeline,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VK_FROM_HANDLE(fd4vk_pipeline, pipeline, _pipeline);

   if (!pipeline)
      return;
   struct ir3_shader *shaders[3] = {
      pipeline->shader, pipeline->vs_shader, pipeline->fs_shader,
   };
   for (unsigned i = 0; i < 3; i++) {
      if (!shaders[i])
         continue;
      for (struct ir3_shader_variant *v = shaders[i]->variants; v; v = v->next) {
         if (v->bo)
            fd_bo_del(v->bo);
         v->bo = NULL;
      }
      ir3_shader_destroy(shaders[i]);
   }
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
   else
      fd4vk_cmd_bind_graphics_pipeline(cmd, pipeline);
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
   struct fd4vk_desc_state *ds =
      pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE ? &cmd->compute
                                                          : &cmd->gfx;
   uint32_t dyn = 0;

   for (uint32_t i = 0; i < setCount; i++) {
      VK_FROM_HANDLE(fd4vk_descriptor_set, set, pDescriptorSets[i]);
      uint32_t s = firstSet + i;

      ds->sets[s] = set;
      memset(ds->dyn_offsets[s], 0, sizeof(ds->dyn_offsets[s]));
      for (uint32_t b = 0; set && b < set->layout->binding_count; b++) {
         const struct fd4vk_set_binding *sb = &set->layout->bindings[b];
         if (!fd4vk_is_dynamic(sb->type))
            continue;
         for (uint32_t e = 0; e < sb->count && dyn < dynamicOffsetCount; e++)
            ds->dyn_offsets[s][sb->first + e] = pDynamicOffsets[dyn++];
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
emit_cs_program(struct fd_ringbuffer *ring, struct fd4vk_device *device,
                const struct ir3_shader_variant *v)
{
   const struct ir3_info *i = &v->info;

   if (v->pvtmem_size) {
      simple_mtx_lock(&device->pvt_lock);
      struct fd4vk_pvt pvt = device->pvt[2];
      simple_mtx_unlock(&device->pvt_lock);
      OUT_PKT0(ring, REG_A4XX_SP_CS_PVT_MEM_PARAM, 3);
      OUT_RING(ring, pvt.param);
      OUT_RELOC(ring, pvt.bo, 0, 0, 0);
      OUT_RING(ring, pvt.size);
   }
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
   OUT_RELOC(ring, v->bo, 0, 0, 0);

   OUT_PKT0(ring, REG_A4XX_SP_CS_LENGTH_REG, 1);
   OUT_RING(ring, v->instrlen);

   /* Preload the instructions, as fd4_emit_shader() does */
   if (v->instrlen <= 32) {
      OUT_PKT3(ring, CP_LOAD_STATE4, 2);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                        CP_LOAD_STATE4_0_NUM_UNIT(v->instrlen));
      OUT_RELOC(ring, v->bo, 0,
                CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER), 0);
   }
}

static void
emit_immediates(struct fd_ringbuffer *ring, enum a4xx_state_block sb,
                const struct ir3_shader_variant *v)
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
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                     CP_LOAD_STATE4_0_NUM_UNIT(size / 4));
   OUT_RING(ring, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   for (int i = 0; i < size; i++)
      OUT_RING(ring, i < (int)v->imm_state.count ? v->imm_state.values[i] : 0);
}

/* Elements of bound binding b of set s the pipeline can see: none when its
 * layout lacks the binding */
static uint32_t
pipeline_binding_elems(const struct fd4vk_pipeline *pipeline, uint32_t s,
                       uint32_t b, const struct fd4vk_set_binding *sb)
{
   if (b >= pipeline->binding_count[s] || pipeline->binding_type[s][b] != sb->type)
      return 0;
   return MIN2(sb->count, pipeline->binding_elems[s][b]);
}

/* The bound buffers of one kind, in the pipeline's slot order */
static void
gather_buffers(const struct fd4vk_desc_state *ds, struct fd4vk_pipeline *pipeline,
               bool ubo, struct fd4vk_descriptor *descs, uint32_t count)
{
   memset(descs, 0, count * sizeof(*descs));

   for (uint32_t s = 0; ds && s < pipeline->set_count; s++) {
      struct fd4vk_descriptor_set *set = ds->sets[s];
      if (!set)
         continue;
      for (uint32_t b = 0; b < set->layout->binding_count; b++) {
         const struct fd4vk_set_binding *sb = &set->layout->bindings[b];
         if (ubo ? !fd4vk_is_ubo(sb->type) : !fd4vk_is_ssbo(sb->type))
            continue;
         const uint32_t elems = pipeline_binding_elems(pipeline, s, b, sb);
         for (uint32_t e = 0; e < elems; e++) {
            uint32_t slot = (ubo ? pipeline->ubo_base[s][b]
                                 : pipeline->slot_base[s][b]) + e;
            if (slot >= count)
               continue;
            descs[slot] = set->descs[sb->first + e];
            descs[slot].offset += ds->dyn_offsets[s][sb->first + e];
         }
      }
   }
}

static void
emit_const_direct(struct fd_ringbuffer *ring, enum a4xx_state_block sb,
                  uint32_t vec4, uint32_t dwords, const uint32_t *data)
{
   OUT_PKT3(ring, CP_LOAD_STATE4, 2 + dwords);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(vec4) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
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
            enum a4xx_state_block sb, const struct fd4vk_desc_state *ds,
            struct fd4vk_pipeline *pipeline,
            const struct ir3_shader_variant *v, const uint32_t *push)
{
   const struct ir3_const_state *cs = ir3_const_state(v);
   const struct ir3_ubo_analysis_state *state = &cs->ubo_state;
   struct fd4vk_descriptor ubos[64];
   /* Ranges ir3 moved into the const file can come from any UBO, while
    * num_ubos only counts those still read through pointers */
   uint32_t num_ubos = MAX2(cs->num_ubos, pipeline->ubo_count + 1);
   if (cs->consts_ubo.idx >= 0)
      num_ubos = MAX2(num_ubos, cs->consts_ubo.idx + 1);
   num_ubos = MIN2(num_ubos, ARRAY_SIZE(ubos));

   if (pipeline->has_push &&
       ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                            v->constlen)) {
      uint32_t dwords = MIN2(pipeline->push_size_vec4 * 4,
                             (v->constlen - pipeline->push_base_vec4) * 4);
      emit_const_direct(ring, sb, pipeline->push_base_vec4, dwords, push);
   }

   gather_buffers(ds, pipeline, true, ubos, num_ubos);
   if (cs->consts_ubo.idx >= 0 && cs->consts_ubo.idx < (int)num_ubos) {
      ubos[cs->consts_ubo.idx] = (struct fd4vk_descriptor) {
         .bo = v->bo,
         .offset = v->info.constant_data_offset,
         .range = v->constant_data_size,
      };
   }

   for (uint32_t i = 0; i < state->num_enabled; i++) {
      const struct ir3_ubo_range *r = &state->range[i];
      uint32_t idx = r->ubo.block;
      if (idx >= num_ubos || !ubos[idx].bo || 16 * v->constlen <= r->offset)
         continue;

      uint32_t size = align(MIN2(r->end - r->start, 16 * v->constlen - r->offset), 64);
      uint64_t src = ubos[idx].offset + r->start;
      struct fd_bo *src_bo = ubos[idx].bo;
      uint64_t bo_size = fd_bo_size(src_bo);

      /* Loads go in groups of 4 vec4s. Near the end of the buffer object,
       * copy what there is into upload space first rather than read past
       * it (or skip the load and leave stale constants). */
      if (src >= bo_size)
         continue;
      if (src + size > bo_size) {
         struct fd_bo *ubo;
         uint32_t uoff;
         uint32_t *map = fd4vk_cmd_upload(cmd, size, 64, &ubo, &uoff);
         if (!map)
            continue;
         memset(map, 0, size);
         uint32_t dwords = MIN2(MIN2(size, bo_size - src) / 4, 128);
         for (uint32_t d = 0; d < dwords; d++) {
            OUT_PKT3(ring, CP_MEM_TO_MEM, 3);
            OUT_RING(ring, 0);
            OUT_RELOC(ring, ubo, uoff + 4 * d, 0, 0);
            OUT_RELOC(ring, src_bo, src + 4 * d, 0, 0);
         }
         /* The CP_LOAD_STATE4 fetch below must see the copies */
         OUT_PKT3(ring, CP_WAIT_MEM_WRITES, 1);
         OUT_RING(ring, 0);
         OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
         OUT_RING(ring, 0);
         OUT_PKT3(ring, CP_WAIT_FOR_ME, 1);
         OUT_RING(ring, 0);
         src_bo = ubo;
         src = uoff;
      }

      OUT_PKT3(ring, CP_LOAD_STATE4, 2);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(r->offset / 16) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(size / 16));
      OUT_RELOC(ring, src_bo, src, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS), 0);
   }

   if (cs->num_ubos &&
       ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_UBO_PTRS,
                            v->constlen)) {
      uint32_t base = cs->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4;
      uint32_t anum = align(cs->num_ubos, 4);

      OUT_PKT3(ring, CP_LOAD_STATE4, 2 + anum);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(base) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(anum / 4));
      OUT_RING(ring, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                        CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      for (uint32_t i = 0; i < anum; i++) {
         if (i < cs->num_ubos && ubos[i].bo)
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
   memcpy((uint8_t *)cmd->push + pInfo->offset, pInfo->pValues,
          pInfo->size);
}

/* As emit_ssbos() in fd4_emit.c */
static void
emit_ssbos(struct fd_ringbuffer *ring, enum a4xx_state_block sb, uint32_t count,
           const struct fd4vk_descriptor *descs)
{
   if (!count)
      return;

   OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 4 * count);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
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
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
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

#define FD4VK_MAX_TEX 32

/* The bound texture, sampler and image descriptors of a pipeline */
struct fd4vk_bound {
   struct fd4vk_descriptor tex[FD4VK_MAX_TEX];
   struct fd4vk_sampler *samp[FD4VK_MAX_TEX];
   struct fd4vk_descriptor img[FD4VK_MAX_TEX];
};

static void
gather_textures(const struct fd4vk_desc_state *ds, struct fd4vk_pipeline *pipeline,
                struct fd4vk_bound *bound)
{
   memset(bound, 0, sizeof(*bound));

   for (uint32_t s = 0; s < pipeline->set_count; s++) {
      struct fd4vk_descriptor_set *set = ds->sets[s];
      if (!set)
         continue;
      for (uint32_t b = 0; b < set->layout->binding_count; b++) {
         const struct fd4vk_set_binding *sb = &set->layout->bindings[b];
         const uint32_t elems = pipeline_binding_elems(pipeline, s, b, sb);
         for (uint32_t e = 0; e < elems; e++) {
            const struct fd4vk_descriptor *d = &set->descs[sb->first + e];
            uint32_t i;
            uint32_t planes = pipeline->tex_planes[s][b];
            for (uint32_t p = 0; fd4vk_is_texture(sb->type) && p < planes; p++) {
               if ((i = pipeline->tex_base[s][b] + e * planes + p) < FD4VK_MAX_TEX) {
                  bound->tex[i] = *d;
                  bound->tex[i].plane = p;
               }
            }
            if (fd4vk_is_sampler(sb->type) &&
                (i = pipeline->samp_base[s][b] + e) < FD4VK_MAX_TEX)
               bound->samp[i] = d->sampler;
            if (fd4vk_is_image(sb->type) &&
                (i = pipeline->img_base[s][b] + e) < FD4VK_MAX_TEX)
               bound->img[i] = *d;
         }
      }
   }
}

/* The bound textures that are ASTC sRGB views: the texture unit returns
 * alpha 1 for those, so the shader samples alpha again from a copy of the
 * descriptor without the sRGB bit */
static uint16_t
astc_srgb_mask(const struct fd4vk_pipeline *pipeline,
               const struct fd4vk_bound *bound)
{
   uint16_t mask = 0;
   for (uint32_t i = 0; i < MIN2(pipeline->tex_count, 16); i++) {
      const struct fd4vk_descriptor *d = &bound->tex[i];
      if (d->iview && d->iview->astc_srgb && !d->plane)
         mask |= 1 << i;
   }
   return mask;
}

/* The variant for the bound textures: texture gather and ASTC sRGB depend
 * on them */
static struct ir3_shader_variant *
pipeline_variant(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline *pipeline,
                 const struct fd4vk_bound *bound)
{
   uint16_t astc = astc_srgb_mask(pipeline, bound);
   if (!pipeline->uses_tg4 && !astc)
      return pipeline->v;

   struct ir3_shader_key key = { .has_per_samp = true, .fastc_srgb = astc };
   for (uint32_t i = 0; pipeline->uses_tg4 && i < MIN2(pipeline->tex_count, 16); i++) {
      const struct fd4vk_descriptor *d = &bound->tex[i];
      key.fsampler_swizzles[i] = d->iview   ? d->iview->swizzle_key
                                 : d->bview ? d->bview->swizzle_key
                                            : 0x688;
   }

   bool created;
   struct ir3_shader_variant *v =
      ir3_shader_get_variant(pipeline->shader, &key, false, false, &created);
   if (!v || !fd4vk_variant_upload(cmd->device, v)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return NULL;
   }
   return v;
}

static void
emit_tex_entry(struct fd_ringbuffer *ring, const struct fd4vk_descriptor *d,
               uint32_t tex0_override, bool override)
{
   if (d->iview && d->iview->bo && d->plane &&
       d->plane < d->iview->plane_count) {
      const struct fd4vk_image_view *iv = d->iview;
      const uint32_t *tex = iv->plane[d->plane - 1].tex;
      OUT_RING(ring, override ? tex0_override : tex[0]);
      OUT_RING(ring, tex[1]);
      OUT_RING(ring, tex[2]);
      OUT_RING(ring, tex[3]);
      OUT_RELOC(ring, iv->plane[d->plane - 1].bo, iv->plane[d->plane - 1].offset,
                iv->plane[d->plane - 1].tex4, 0);
   } else if (d->iview && d->iview->bo) {
      const struct fd4vk_image_view *iv = d->iview;
      OUT_RING(ring, override ? tex0_override : iv->tex[0]);
      OUT_RING(ring, iv->tex[1]);
      OUT_RING(ring, iv->tex[2]);
      OUT_RING(ring, iv->tex[3]);
      OUT_RELOC(ring, iv->bo, iv->offset, iv->tex4, 0);
   } else if (d->bview) {
      const struct fd4vk_buffer_view *bv = d->bview;
      OUT_RING(ring, override ? tex0_override : bv->tex[0]);
      OUT_RING(ring, bv->tex[1]);
      OUT_RING(ring, bv->tex[2]);
      OUT_RING(ring, bv->tex[3]);
      OUT_RELOC(ring, bv->bo, bv->offset, 0, 0);
   } else {
      for (int i = 0; i < 5; i++)
         OUT_RING(ring, 0);
   }
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
}

static uint32_t
tg4_tex0(const struct fd4vk_descriptor *d)
{
   uint32_t tex0 = d->iview ? d->iview->tex[0] : d->bview ? d->bview->tex[0] : 0;
   enum pipe_format format = d->iview ? d->iview->format : PIPE_FORMAT_NONE;

   tex0 &= ~(0xfff << 4);
   tex0 |= A4XX_TEX_CONST_0_SWIZ_X(A4XX_TEX_X) |
           A4XX_TEX_CONST_0_SWIZ_Y(A4XX_TEX_Y) |
           A4XX_TEX_CONST_0_SWIZ_Z(A4XX_TEX_Z) |
           A4XX_TEX_CONST_0_SWIZ_W(A4XX_TEX_W);

   /* Integer formats are gathered as unorm and fixed up in the shader, as
    * emit_textures() in fd4_emit.c */
   if (format != PIPE_FORMAT_NONE && util_format_is_pure_integer(format)) {
      enum a4xx_tex_fmt fmt;
      switch (fd4_pipe2tex(format)) {
      case TFMT4_8_8_8_8_UINT: case TFMT4_8_8_8_8_SINT: fmt = TFMT4_8_8_8_8_UNORM; break;
      case TFMT4_8_8_UINT: case TFMT4_8_8_SINT: fmt = TFMT4_8_8_UNORM; break;
      case TFMT4_8_UINT: case TFMT4_8_SINT: fmt = TFMT4_8_UNORM; break;
      case TFMT4_16_16_16_16_UINT: case TFMT4_16_16_16_16_SINT: fmt = TFMT4_16_16_16_16_UNORM; break;
      case TFMT4_16_16_UINT: case TFMT4_16_16_SINT: fmt = TFMT4_16_16_UNORM; break;
      case TFMT4_16_UINT: case TFMT4_16_SINT: fmt = TFMT4_16_UNORM; break;
      case TFMT4_32_32_32_32_UINT: case TFMT4_32_32_32_32_SINT: fmt = TFMT4_32_32_32_32_FLOAT; break;
      case TFMT4_32_32_UINT: case TFMT4_32_32_SINT: fmt = TFMT4_32_32_FLOAT; break;
      case TFMT4_32_UINT: case TFMT4_32_SINT: fmt = TFMT4_32_FLOAT; break;
      case TFMT4_10_10_10_2_UINT: fmt = TFMT4_10_10_10_2_UNORM; break;
      default: fmt = fd4_pipe2tex(format); break;
      }
      tex0 = (tex0 & ~A4XX_TEX_CONST_0_FMT__MASK) | A4XX_TEX_CONST_0_FMT(fmt);
   }
   return tex0;
}

/* Gathers of integer textures read them as unorm (or 32-bit float) and the
 * shader scales the result back (ir3 tg4 fix-up): their border is then the
 * float one, which an integer border color leaves 0. Fill it with what the
 * fix-up turns into the integer border. The sampler is taken as the one of
 * the texture with its index (combined image samplers). */
static void
tg4_int_border(uint8_t *entry, const struct fd4vk_sampler *samp,
               const struct fd4vk_image_view *iv)
{
   if (!iv || !vk_border_color_is_int(samp->vk.border_color) ||
       !util_format_is_pure_integer(iv->format))
      return;

   const struct util_format_description *desc = util_format_description(iv->format);
   int c = util_format_get_first_non_void_channel(iv->format);
   if (c < 0)
      return;
   unsigned bits = desc->channel[c].size;
   VkClearColorValue border = samp->vk.border_color_value;
   uint16_t *bcolor = (uint16_t *)entry;
   uint32_t *bcolor32 = (uint32_t *)&bcolor[16];

   for (unsigned j = 0; j < 4; j++) {
      uint32_t v = border.uint32[j];
      if (bits == 32) {
         bcolor32[j] = v;
         bcolor[j] = 0;
         continue;
      }
      /* 10_10_10_2: alpha has 2 bits */
      unsigned b = bits == 10 && j == 3 ? 2 : bits;
      float f = (float)(v & ((1u << b) - 1)) / (float)((1u << b) - 1);
      bcolor32[j] = fui(f);
      bcolor[j] = _mesa_float_to_half(f);
   }
}

/* VK B4G4R4A4 views (A4R4G4B4 in pipe terms) read their texels through
 * the B4G4R4A4 decoder with a reordering swizzle (see the views); the
 * border colour does not go through that reordering, so its channels go
 * where the view reads them: R, G, B, A from entries 1, 2, 3, 0 */
static void
view_border(uint8_t *entry, const struct fd4vk_image_view *iv)
{
   if (!iv || iv->format != PIPE_FORMAT_A4R4G4B4_UNORM)
      return;

   static const unsigned slot[4] = { 1, 2, 3, 0 };
   uint16_t *bcolor = (uint16_t *)entry;
   uint32_t *bcolor32 = (uint32_t *)&bcolor[16];
   uint16_t h[4];
   uint32_t f[4];
   for (unsigned i = 0; i < 4; i++) {
      h[i] = bcolor[i];
      f[i] = bcolor32[i];
   }
   for (unsigned i = 0; i < 4; i++) {
      bcolor[slot[i]] = h[i];
      bcolor32[slot[i]] = f[i];
   }
}

/* Samplers, textures and border colors of a stage, as emit_textures() */
static void
emit_textures(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
              enum a4xx_state_block sb, uint32_t bcolor_reg,
              const struct ir3_shader_variant *v,
              struct fd4vk_pipeline *pipeline, const struct fd4vk_bound *bound)
{
   uint32_t num_tex = MIN2(pipeline->tex_count, FD4VK_MAX_TEX);
   uint32_t num_samp = MIN2(pipeline->samp_count, FD4VK_MAX_TEX);
   bool needs_border = false;

   if (num_tex || num_samp) {
      uint32_t n = align(MAX2(num_samp, 1), 2);
      OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 2 * n);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(n));
      OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
                        CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      for (uint32_t i = 0; i < n; i++) {
         const struct fd4vk_sampler *s = i < num_samp ? bound->samp[i] : NULL;
         OUT_RING(ring, s ? s->samp[0] : 0);
         OUT_RING(ring, s ? s->samp[1] : 0);
         needs_border |= s && s->needs_border;
      }
   }

   /* ASTC sRGB alpha and gather copies of descriptors go after the
    * textures the shader samples, as the compiler numbered them */
   uint32_t total = num_tex;
   if (v->astc_srgb.count)
      total = MAX2(total, v->astc_srgb.base + v->astc_srgb.count);
   if (v->tg4.count)
      total = MAX2(total, v->tg4.base + v->tg4.count);
   total = MIN2(total, 16);
   if (total) {
      OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 8 * total);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(total));
      OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
                        CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      for (uint32_t i = 0; i < total; i++) {
         static const struct fd4vk_descriptor none;
         if (v->tg4.count && i >= v->tg4.base &&
             i < v->tg4.base + v->tg4.count) {
            const struct fd4vk_descriptor *d =
               &bound->tex[v->tg4.orig_idx[i - v->tg4.base]];
            emit_tex_entry(ring, d, tg4_tex0(d), true);
         } else if (v->astc_srgb.count && i >= v->astc_srgb.base &&
                    i < v->astc_srgb.base + v->astc_srgb.count) {
            const struct fd4vk_descriptor *d =
               &bound->tex[v->astc_srgb.orig_idx[i - v->astc_srgb.base]];
            uint32_t tex0 = d->iview ? d->iview->tex[0] : 0;
            emit_tex_entry(ring, d, tex0 & ~A4XX_TEX_CONST_0_SRGB, true);
         } else {
            emit_tex_entry(ring, i < num_tex ? &bound->tex[i] : &none, 0, false);
         }
      }
   }

   if (needs_border) {
      struct fd_bo *bo;
      uint32_t offset;
      uint8_t *map = fd4vk_cmd_upload(cmd, num_samp * FD4VK_BORDER_SIZE,
                                      FD4VK_BORDER_SIZE, &bo, &offset);
      if (map) {
         for (uint32_t i = 0; i < num_samp; i++) {
            if (bound->samp[i]) {
               memcpy(map + i * FD4VK_BORDER_SIZE, bound->samp[i]->border,
                      FD4VK_BORDER_SIZE);
               const struct fd4vk_image_view *iv =
                  i < FD4VK_MAX_TEX ? bound->tex[i].iview : NULL;
               if (pipeline->uses_tg4)
                  tg4_int_border(map + i * FD4VK_BORDER_SIZE, bound->samp[i], iv);
               view_border(map + i * FD4VK_BORDER_SIZE, iv);
            }
         }
         OUT_PKT0(ring, bcolor_reg, 1);
         OUT_RELOC(ring, bo, offset, 0, 0);
      }
   }
}

/* Storage images after the SSBOs, as fd4_emit_images() */
static void
emit_images(struct fd_ringbuffer *ring, enum a4xx_state_block texsb,
            enum a4xx_state_block imgsb, const struct ir3_shader_variant *v,
            struct fd4vk_pipeline *pipeline, const struct fd4vk_bound *bound)
{
   const struct ir3_ibo_mapping *m = &v->image_mapping;

   for (uint32_t i = 0; i < MIN2(pipeline->img_count, FD4VK_MAX_TEX); i++) {
      const struct fd4vk_descriptor *d = &bound->img[i];
      const struct fd4vk_storage_state *st;
      struct fd_bo *bo;
      uint64_t offset;
      enum pipe_format format;

      if (d->iview && d->iview->image->mem) {
         st = &d->iview->storage;
         bo = d->iview->image->mem->bo;
         offset = d->iview->offset;
         format = d->iview->format;
      } else if (d->bview) {
         st = &d->bview->storage;
         bo = d->bview->bo;
         offset = d->bview->offset;
         format = vk_format_to_pipe_format(d->bview->vk.format);
      } else {
         continue;
      }

      if (m->image_to_tex[i] != UAV_INVALID) {
         OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 8);
         OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(m->image_to_tex[i] + m->tex_base) |
                           CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                           CP_LOAD_STATE4_0_STATE_BLOCK(texsb) |
                           CP_LOAD_STATE4_0_NUM_UNIT(1));
         OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
                           CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
         OUT_RING(ring, A4XX_TEX_CONST_0_FMT(fd4_pipe2tex(format)) |
                           A4XX_TEX_CONST_0_TYPE(st->type) |
                           fd4_tex_swiz(format, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y,
                                        PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W) |
                           COND(util_format_is_srgb(format),
                                A4XX_TEX_CONST_0_SRGB));
         OUT_RING(ring, A4XX_TEX_CONST_1_WIDTH(st->width) |
                           A4XX_TEX_CONST_1_HEIGHT(st->height));
         OUT_RING(ring, A4XX_TEX_CONST_2_PITCHALIGN(st->pitchalign) |
                           A4XX_TEX_CONST_2_PITCH(st->pitch) |
                           COND(st->buffer, A4XX_TEX_CONST_2_BUFFER));
         OUT_RING(ring, A4XX_TEX_CONST_3_DEPTH(st->depth) |
                           A4XX_TEX_CONST_3_LAYERSZ(st->array_pitch));
         OUT_RELOC(ring, bo, offset, st->tex4, 0);
         OUT_RING(ring, 0);
         OUT_RING(ring, 0);
         OUT_RING(ring, 0);

         /* The texture unit loads through the sampler of the slot as
          * well (in pairs, as fd4_image.c): default state, not whatever an
          * earlier draw or another process left there */
         OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 4);
         OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(m->image_to_tex[i] + m->tex_base) |
                           CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                           CP_LOAD_STATE4_0_STATE_BLOCK(texsb) |
                           CP_LOAD_STATE4_0_NUM_UNIT(2));
         OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
                           CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
         OUT_RING(ring, 0);
         OUT_RING(ring, 0);
         OUT_RING(ring, 0);
         OUT_RING(ring, 0);
      }

      uint32_t slot = v->num_ssbos + i;
      OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 4);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(slot) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(imgsb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(1));
      OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(0) |
                        CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      OUT_RELOC(ring, bo, offset, 0, 0);
      OUT_RING(ring, A4XX_SSBO_0_1_PITCH(st->pitch));
      OUT_RING(ring, A4XX_SSBO_0_2_ARRAY_PITCH(st->array_pitch));
      OUT_RING(ring, A4XX_SSBO_0_3_CPP(st->cpp));

      OUT_PKT3(ring, CP_LOAD_STATE4, 2 + 2);
      OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(slot) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(imgsb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(1));
      OUT_RING(ring, CP_LOAD_STATE4_1_STATE_TYPE(1) |
                        CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      OUT_RING(ring, A4XX_SSBO_1_0_CPP(st->cpp) | A4XX_SSBO_1_0_FMT(st->fmt) |
                        A4XX_SSBO_1_0_WIDTH(st->width));
      OUT_RING(ring, A4XX_SSBO_1_1_HEIGHT(st->height) |
                        A4XX_SSBO_1_1_DEPTH(st->depth));
   }
}

static void
emit_dispatch_full(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline *pipeline,
                   const struct fd4vk_desc_state *ds,
                   const struct fd4vk_descriptor *ssbos,
                   const struct fd4vk_bound *bound, const uint32_t *push,
                   uint32_t baseX, uint32_t baseY, uint32_t baseZ, uint32_t x,
                   uint32_t y, uint32_t z, struct fd_bo *ind_bo,
                   uint64_t ind_offset)
{
   static const struct fd4vk_bound no_textures;
   if (!bound)
      bound = &no_textures;

   const struct ir3_shader_variant *v = pipeline_variant(cmd, pipeline, bound);
   if (!v)
      return;

   uint32_t ssbo_count = MIN2(pipeline->ssbo_count, FD4VK_MAX_SSBOS);
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(
      cmd, 640 + 4 * v->imm_state.count + 6 * ssbo_count +
              4 * pipeline->ubo_count + 24 * IR3_MAX_UBO_PUSH_RANGES + 700 +
              2 * FD4VK_MAX_TEX + 8 * 16 +
              32 * pipeline->img_count);
   if (!ring)
      return;

   if (!cmd->restored) {
      emit_restore(ring);
      cmd->restored = true;
   }

   emit_cs_program(ring, cmd->device, v);

   emit_textures(cmd, ring, SB4_CS_TEX, REG_A4XX_TPL1_TP_CS_BORDER_COLOR_BASE_ADDR,
                 v, pipeline, bound);
   OUT_PKT0(ring, REG_A4XX_TPL1_TP_FS_TEX_COUNT, 1);
   /* The register also holds the FS count, which draws rely on */
   OUT_RING(ring, A4XX_TPL1_TP_FS_TEX_COUNT_FS(16) |
                     A4XX_TPL1_TP_FS_TEX_COUNT_CS(
                        pipeline->img_count ? 0x80
                                            : MAX2(pipeline->tex_count,
                                                   MAX2(v->tg4.base + v->tg4.count,
                                                        v->astc_srgb.base +
                                                           v->astc_srgb.count))));

   emit_ssbos(ring, SB4_CS_SSBO, ssbo_count, ssbos);
   emit_images(ring, SB4_CS_TEX, SB4_CS_SSBO, v, pipeline, bound);
   emit_consts(cmd, ring, SB4_CS_SHADER, ds, pipeline, v, push);
   emit_immediates(ring, SB4_CS_SHADER, v);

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

   if (ind_bo) {
      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
      OUT_PKT3(ring, CP_EXEC_CS_INDIRECT, 3);
      OUT_RING(ring, 0x00000000);
      OUT_RELOC(ring, ind_bo, ind_offset, 0, 0);
      OUT_RING(ring, A4XX_CP_EXEC_CS_INDIRECT_2_LOCALSIZEX(ls[0] - 1) |
                        A4XX_CP_EXEC_CS_INDIRECT_2_LOCALSIZEY(ls[1] - 1) |
                        A4XX_CP_EXEC_CS_INDIRECT_2_LOCALSIZEZ(ls[2] - 1));
      return;
   }

   OUT_PKT3(ring, CP_EXEC_CS, 4);
   OUT_RING(ring, 0x00000000);
   OUT_RING(ring, CP_EXEC_CS_1_NGROUPS_X(x));
   OUT_RING(ring, CP_EXEC_CS_2_NGROUPS_Y(y));
   OUT_RING(ring, CP_EXEC_CS_3_NGROUPS_Z(z));
}

static void
emit_dispatch(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline *pipeline,
              const struct fd4vk_desc_state *ds,
              const struct fd4vk_descriptor *ssbos,
              const struct fd4vk_bound *bound, const uint32_t *push,
              uint32_t baseX, uint32_t baseY, uint32_t baseZ, uint32_t x,
              uint32_t y, uint32_t z)
{
   emit_dispatch_full(cmd, pipeline, ds, ssbos, bound, push, baseX, baseY,
                      baseZ, x, y, z, NULL, 0);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                          VkDeviceSize offset)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, _buffer);
   struct fd4vk_pipeline *pipeline = cmd->compute.pipeline;
   struct fd4vk_descriptor ssbos[FD4VK_MAX_SSBOS];
   struct fd4vk_bound bound;

   if (!pipeline)
      return;
   gather_buffers(&cmd->compute, pipeline, false, ssbos,
                  MIN2(pipeline->ssbo_count, FD4VK_MAX_SSBOS));
   gather_textures(&cmd->compute, pipeline, &bound);
   emit_dispatch_full(cmd, pipeline, &cmd->compute, ssbos, &bound, cmd->push,
                      0, 0, 0, 1, 1, 1, buffer->mem->bo,
                      buffer->offset + offset);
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

   struct fd4vk_bound bound;

   gather_buffers(&cmd->compute, pipeline, false, ssbos,
                  MIN2(pipeline->ssbo_count, FD4VK_MAX_SSBOS));
   gather_textures(&cmd->compute, pipeline, &bound);
   emit_dispatch(cmd, pipeline, &cmd->compute, ssbos, &bound, cmd->push, baseX,
                 baseY, baseZ, x, y, z);
}

/* Internal pipelines */

static VkResult
meta_pipeline(struct fd4vk_device *device, const uint32_t *code, size_t size,
              VkPipeline *pipeline)
{
   VkDevice _device = fd4vk_device_to_handle(device);
   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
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
                                       pipeline);
}

static VkResult
meta_init_locked(struct fd4vk_device *device)
{
   VkDevice _device = fd4vk_device_to_handle(device);
   VkResult result;

   if (device->qresolve_pipeline)
      return VK_SUCCESS;

   if (!device->meta_set_layout) {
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
   }

   if (!device->meta_layout) {
      const VkPushConstantRange range = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 64 };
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
   }

   if (!device->copy_pipeline) {
      result = meta_pipeline(device, fd4vk_copy_spv, sizeof(fd4vk_copy_spv),
                             &device->copy_pipeline);
      if (result != VK_SUCCESS)
         return result;
   }

   if (!device->fill_pipeline) {
      result = meta_pipeline(device, fd4vk_fill_spv, sizeof(fd4vk_fill_spv),
                             &device->fill_pipeline);
      if (result != VK_SUCCESS)
         return result;
   }

   return meta_pipeline(device, fd4vk_qresolve_spv, sizeof(fd4vk_qresolve_spv),
                        &device->qresolve_pipeline);
}

static bool
meta_get(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline **copy,
         struct fd4vk_pipeline **fill)
{
   struct fd4vk_device *device = cmd->device;

   simple_mtx_lock(&device->meta_lock);
   VkResult result = meta_init_locked(device);
   simple_mtx_unlock(&device->meta_lock);

   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }
   *copy = fd4vk_pipeline_from_handle(device->copy_pipeline);
   *fill = fd4vk_pipeline_from_handle(device->fill_pipeline);
   return true;
}

void
fd4vk_meta_finish(struct fd4vk_device *device)
{
   VkDevice _device = fd4vk_device_to_handle(device);

   fd4vk_DestroyPipeline(_device, device->copy_pipeline, NULL);
   fd4vk_DestroyPipeline(_device, device->fill_pipeline, NULL);
   fd4vk_DestroyPipeline(_device, device->qresolve_pipeline, NULL);
   if (device->meta_layout)
      device->vk.dispatch_table.DestroyPipelineLayout(_device,
                                                      device->meta_layout, NULL);
   if (device->meta_set_layout)
      vk_descriptor_set_layout_unref(
         &device->vk, vk_descriptor_set_layout_from_handle(device->meta_set_layout));
}

/* A rectangle of bytes in a buffer object: rows of row_bytes, pitch apart,
 * in layers layer_size apart */
struct fd4vk_rows {
   struct fd_bo *bo;
   uint64_t offset;
   uint32_t pitch, layer_size;
};

static uint64_t
rows_extent(const struct fd4vk_rows *r, uint32_t row_bytes, uint32_t rows,
            uint32_t layers)
{
   return (uint64_t)(layers - 1) * r->layer_size +
          (uint64_t)(rows - 1) * r->pitch + row_bytes;
}

/* Copy rows between buffer objects; one dispatch for up to 65535 rows and
 * layers */
enum fd4vk_copy_mode {
   COPY_BYTES = 0,
   COPY_MASKED = 1,    /* dst = (dst & ~mask) | (src & mask) */
   COPY_S8_UNPACK = 2, /* S8 bytes -> top byte of dwords */
   COPY_S8_PACK = 3,   /* top byte of dwords -> S8 bytes */
   COPY_AND = 4,       /* dst = src & mask */
};

static void
meta_copy_rows_mode(struct fd4vk_cmd_buffer *cmd, const struct fd4vk_rows *src,
                    const struct fd4vk_rows *dst, uint32_t row_bytes,
                    uint32_t rows, uint32_t layers, enum fd4vk_copy_mode mode,
                    uint32_t mask, uint32_t src_row_bytes)
{
   struct fd4vk_pipeline *copy, *fill;

   if (!row_bytes || !rows || !layers || !meta_get(cmd, &copy, &fill))
      return;

   uint32_t src_rem = src->offset & 63, dst_rem = dst->offset & 63;
   struct fd4vk_descriptor ssbos[2] = {
      { src->bo, src->offset - src_rem,
        align(src_rem + rows_extent(src, src_row_bytes, rows, layers), 4) + 4 },
      { dst->bo, dst->offset - dst_rem,
        align(dst_rem + rows_extent(dst, row_bytes, rows, layers), 4) + 4 },
   };
   uint32_t push[16] = {
      src_rem, dst_rem, row_bytes, src->pitch, dst->pitch, src->layer_size,
      dst->layer_size, mode, mask,
   };
   uint32_t dwords = DIV_ROUND_UP(row_bytes + 3, 4) + 1;

   emit_dispatch(cmd, copy, NULL, ssbos, NULL, push, 0, 0, 0,
                 DIV_ROUND_UP(dwords, 64), rows, layers);
}

static void
meta_copy_rows(struct fd4vk_cmd_buffer *cmd, const struct fd4vk_rows *src,
               const struct fd4vk_rows *dst, uint32_t row_bytes, uint32_t rows,
               uint32_t layers)
{
   meta_copy_rows_mode(cmd, src, dst, row_bytes, rows, layers, COPY_BYTES, 0,
                       row_bytes);
}

/* Fill rows with a repeated cpp-byte pattern under a byte mask */
static void
meta_fill_rows(struct fd4vk_cmd_buffer *cmd, const struct fd4vk_rows *dst,
               uint32_t row_bytes, uint32_t rows, uint32_t layers,
               uint32_t cpp, const uint32_t pattern[4], const uint32_t mask[4])
{
   struct fd4vk_pipeline *copy, *fill;

   if (!row_bytes || !rows || !layers || !meta_get(cmd, &copy, &fill))
      return;

   uint32_t dst_rem = dst->offset & 63;
   struct fd4vk_descriptor ssbos[2] = {
      { dst->bo, dst->offset - dst_rem, 4 },
      { dst->bo, dst->offset - dst_rem,
        align(dst_rem + rows_extent(dst, row_bytes, rows, layers), 4) + 4 },
   };
   uint32_t push[16] = {
      dst_rem, row_bytes, dst->pitch, dst->layer_size, cpp, 0, 0, 0,
      pattern[0], pattern[1], pattern[2], pattern[3],
      mask[0], mask[1], mask[2], mask[3],
   };
   uint32_t dwords = DIV_ROUND_UP(row_bytes + 3, 4) + 1;

   emit_dispatch(cmd, fill, NULL, ssbos, NULL, push, 0, 0, 0,
                 DIV_ROUND_UP(dwords, 64), rows, layers);
}

void
fd4vk_meta_query_resolve(struct fd4vk_cmd_buffer *cmd, struct fd_bo *src,
                         uint64_t src_offset, uint32_t ntiles, uint32_t stride,
                         uint32_t start_off, uint32_t end_off,
                         struct fd_bo *dst, uint64_t dst_offset, bool final)
{
   struct fd4vk_pipeline *copy, *fill;

   if (!meta_get(cmd, &copy, &fill))
      return;

   struct fd4vk_pipeline *pipeline =
      fd4vk_pipeline_from_handle(cmd->device->qresolve_pipeline);
   uint32_t src_rem = src_offset & 63, dst_rem = dst_offset & 63;
   struct fd4vk_descriptor ssbos[2] = {
      { src, src_offset - src_rem, align(src_rem + ntiles * stride, 4) + 4 },
      { dst, dst_offset - dst_rem, dst_rem + 16 },
   };
   uint32_t push[16] = {
      src_rem, dst_rem, ntiles, stride, start_off, end_off, final,
   };

   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 8);
   if (ring) {
      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
   }
   emit_dispatch(cmd, pipeline, NULL, ssbos, NULL, push, 0, 0, 0, 1, 1, 1);
}

static void
meta_copy(struct fd4vk_cmd_buffer *cmd, struct fd_bo *src_bo, uint64_t src,
          struct fd_bo *dst_bo, uint64_t dst, uint64_t size)
{
   /* Up to 64K rows of 64K per dispatch */
   const uint32_t row = 65536;

   while (size) {
      uint64_t rows = MIN2(size / row, 65535);
      if (rows) {
         struct fd4vk_rows s = { src_bo, src, row, 0 };
         struct fd4vk_rows d = { dst_bo, dst, row, 0 };
         meta_copy_rows(cmd, &s, &d, row, rows, 1);
      } else {
         rows = 1;
         struct fd4vk_rows s = { src_bo, src, 0, 0 };
         struct fd4vk_rows d = { dst_bo, dst, 0, 0 };
         meta_copy_rows(cmd, &s, &d, size, 1, 1);
         return;
      }
      src += rows * row;
      dst += rows * row;
      size -= rows * row;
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

/* The rows of an image region: level, first layer (or 3D slice) and texel
 * offset; returns the layer count through *layers */
static struct fd4vk_rows
image_rows(const struct fd4vk_image *image, const VkImageSubresourceLayers *sub,
           VkOffset3D offset, VkExtent3D extent, uint32_t *layers)
{
   const uint32_t plane = fd4vk_image_aspect_plane(image, sub->aspectMask);
   const struct fdl_layout *l = fd4vk_image_plane_layout(image, plane);
   enum pipe_format format = l->format;
   uint32_t bw = util_format_get_blockwidth(format);
   uint32_t bh = util_format_get_blockheight(format);
   uint32_t level = sub->mipLevel;
   bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   uint32_t layer = is_3d ? offset.z : sub->baseArrayLayer;

   *layers = is_3d ? extent.depth
                   : vk_image_subresource_layer_count(&image->vk, sub);

   return (struct fd4vk_rows) {
      .bo = image->plane_mem[plane]->bo,
      .offset = fd4vk_image_plane_offset(image, plane, level, layer) +
                (offset.y / bh) * fdl_pitch(l, level) +
                (offset.x / bw) * l->cpp,
      .pitch = fdl_pitch(l, level),
      .layer_size = fdl_layer_stride(l, level),
   };
}

static void
buffer_image_copy(struct fd4vk_cmd_buffer *cmd, struct fd4vk_buffer *buffer,
                  struct fd4vk_image *image, const VkBufferImageCopy2 *r,
                  bool to_image)
{
   const struct fdl_layout *l = fd4vk_image_plane_layout(
      image, fd4vk_image_aspect_plane(image, r->imageSubresource.aspectMask));
   enum pipe_format format = l->format;
   uint32_t bw = util_format_get_blockwidth(format);
   uint32_t bh = util_format_get_blockheight(format);
   uint32_t cpp = l->cpp;
   VkExtent3D extent = vk_image_sanitize_extent(&image->vk, r->imageExtent);
   uint32_t row_len = r->bufferRowLength ? r->bufferRowLength : extent.width;
   uint32_t img_h = r->bufferImageHeight ? r->bufferImageHeight : extent.height;
   uint32_t layers;

   struct fd4vk_rows img = image_rows(image, &r->imageSubresource,
                                      vk_image_sanitize_offset(&image->vk,
                                                               r->imageOffset),
                                      extent, &layers);
   struct fd4vk_rows buf = {
      .bo = buffer->mem->bo,
      .offset = buffer->offset + r->bufferOffset,
      .pitch = DIV_ROUND_UP(row_len, bw) * cpp,
      .layer_size = DIV_ROUND_UP(row_len, bw) * cpp * DIV_ROUND_UP(img_h, bh),
   };
   uint32_t row_bytes = DIV_ROUND_UP(extent.width, bw) * cpp;
   uint32_t rows = DIV_ROUND_UP(extent.height, bh);
   VkImageAspectFlags aspect = r->imageSubresource.aspectMask;

   if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
       aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      /* The buffer has one stencil byte per texel */
      buf.pitch = DIV_ROUND_UP(row_len, bw);
      buf.layer_size = buf.pitch * DIV_ROUND_UP(img_h, bh);
      if (to_image)
         meta_copy_rows_mode(cmd, &buf, &img, row_bytes, rows, layers,
                             COPY_S8_UNPACK, 0, extent.width);
      else
         meta_copy_rows_mode(cmd, &img, &buf, extent.width, rows, layers,
                             COPY_S8_PACK, 0, row_bytes);
      return;
   }
   if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
       aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      /* D24 in the low bits of each dword; keep the image's stencil */
      if (to_image)
         meta_copy_rows_mode(cmd, &buf, &img, row_bytes, rows, layers,
                             COPY_MASKED, 0x00ffffff, row_bytes);
      else
         meta_copy_rows_mode(cmd, &img, &buf, row_bytes, rows, layers,
                             COPY_AND, 0x00ffffff, row_bytes);
      return;
   }

   if (to_image)
      meta_copy_rows(cmd, &buf, &img, row_bytes, rows, layers);
   else
      meta_copy_rows(cmd, &img, &buf, row_bytes, rows, layers);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                            const VkCopyBufferToImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, pInfo->srcBuffer);
   VK_FROM_HANDLE(fd4vk_image, image, pInfo->dstImage);

   for (uint32_t i = 0; i < pInfo->regionCount; i++)
      buffer_image_copy(cmd, buffer, image, &pInfo->pRegions[i], true);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                            const VkCopyImageToBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_image, image, pInfo->srcImage);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, pInfo->dstBuffer);

   for (uint32_t i = 0; i < pInfo->regionCount; i++)
      buffer_image_copy(cmd, buffer, image, &pInfo->pRegions[i], false);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                    const VkCopyImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(fd4vk_image, dst, pInfo->dstImage);

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkImageCopy2 *r = &pInfo->pRegions[i];
      /* Separate stencil: depth and stencil are copies of their planes */
      if (src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
          r->srcSubresource.aspectMask ==
             (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
         VkImageCopy2 split[2] = { *r, *r };
         split[0].srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
         split[0].dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
         split[1].srcSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
         split[1].dstSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
         VkCopyImageInfo2 info = *pInfo;
         info.regionCount = 2;
         info.pRegions = split;
         fd4vk_CmdCopyImage2(commandBuffer, &info);
         continue;
      }
      const struct fdl_layout *sl = fd4vk_image_plane_layout(
         src, fd4vk_image_aspect_plane(src, r->srcSubresource.aspectMask));
      const struct fdl_layout *dl_ = fd4vk_image_plane_layout(
         dst, fd4vk_image_aspect_plane(dst, r->dstSubresource.aspectMask));
      enum pipe_format sfmt = sl->format;
      enum pipe_format dfmt = dl_->format;
      VkExtent3D extent = vk_image_sanitize_extent(&src->vk, r->extent);
      uint32_t sn, dn;

      struct fd4vk_rows s = image_rows(src, &r->srcSubresource,
                                       vk_image_sanitize_offset(&src->vk,
                                                                r->srcOffset),
                                       extent, &sn);
      /* Compressed <-> uncompressed copies count source blocks */
      VkExtent3D dext = {
         DIV_ROUND_UP(extent.width, util_format_get_blockwidth(sfmt)) *
            util_format_get_blockwidth(dfmt),
         DIV_ROUND_UP(extent.height, util_format_get_blockheight(sfmt)) *
            util_format_get_blockheight(dfmt),
         extent.depth,
      };
      struct fd4vk_rows d = image_rows(dst, &r->dstSubresource,
                                       vk_image_sanitize_offset(&dst->vk,
                                                                r->dstOffset),
                                       dext, &dn);
      uint32_t row_bytes =
         DIV_ROUND_UP(extent.width, util_format_get_blockwidth(sfmt)) *
         sl->cpp;
      uint32_t rows =
         DIV_ROUND_UP(extent.height, util_format_get_blockheight(sfmt));

      /* 2D layers <-> 3D slices: the 2D side has the count */
      bool s3 = src->vk.image_type == VK_IMAGE_TYPE_3D;
      bool d3 = dst->vk.image_type == VK_IMAGE_TYPE_3D;
      uint32_t layers = s3 == d3 ? MIN2(sn, dn) : s3 ? dn : sn;
      VkImageAspectFlags aspect = r->srcSubresource.aspectMask;
      if (sfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
          aspect != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
         meta_copy_rows_mode(cmd, &s, &d, row_bytes, rows, layers, COPY_MASKED,
                             aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? 0x00ffffff
                                                                 : 0xff000000,
                             row_bytes);
      } else {
         meta_copy_rows(cmd, &s, &d, row_bytes, rows, layers);
      }
   }
}

static void
clear_plane(struct fd4vk_cmd_buffer *cmd, struct fd4vk_image *image,
            uint32_t plane, const VkImageSubresourceRange *range, uint32_t cpp,
            const uint32_t pattern[4], const uint32_t mask[4])
{
   const struct fdl_layout *l = fd4vk_image_plane_layout(image, plane);
   enum pipe_format format = l->format;
   uint32_t levels = vk_image_subresource_level_count(&image->vk, range);

   for (uint32_t i = 0; i < levels; i++) {
      uint32_t level = range->baseMipLevel + i;
      VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
      bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
      struct fd4vk_rows rows = {
         .bo = image->plane_mem[plane]->bo,
         .offset = fd4vk_image_plane_offset(image, plane, level,
                                            is_3d ? 0 : range->baseArrayLayer),
         .pitch = fdl_pitch(l, level),
         .layer_size = fdl_layer_stride(l, level),
      };
      uint32_t layers = is_3d ? ext.depth
                              : vk_image_subresource_layer_count(&image->vk,
                                                                 range);
      /* cpp: the pattern's size; multisampled pixels repeat it per sample */
      meta_fill_rows(cmd, &rows,
                     DIV_ROUND_UP(ext.width, util_format_get_blockwidth(format)) *
                        l->cpp,
                     DIV_ROUND_UP(ext.height, util_format_get_blockheight(format)),
                     layers, cpp, pattern, mask);
   }
}

static void
clear_subresources(struct fd4vk_cmd_buffer *cmd, struct fd4vk_image *image,
                   const VkImageSubresourceRange *range, uint32_t cpp,
                   const uint32_t pattern[4], const uint32_t mask[4])
{
   clear_plane(cmd, image, 0, range, cpp, pattern, mask);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                         VkImageLayout layout, const VkClearColorValue *color,
                         uint32_t rangeCount,
                         const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_image, image, _image);
   uint32_t pattern[4] = { 0 };
   const uint32_t mask[4] = { ~0u, ~0u, ~0u, ~0u };

   util_format_pack_rgba(image->layout.format, pattern, color->uint32, 1);
   for (uint32_t i = 0; i < rangeCount; i++)
      clear_subresources(cmd, image, &pRanges[i],
                         util_format_get_blocksize(image->layout.format),
                         pattern, mask);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage _image,
                                VkImageLayout layout,
                                const VkClearDepthStencilValue *value,
                                uint32_t rangeCount,
                                const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_image, image, _image);
   enum pipe_format format = image->layout.format;

   for (uint32_t i = 0; i < rangeCount; i++) {
      uint32_t pattern[4] = { 0 }, mask[4] = { 0 };
      VkImageAspectFlags aspects = pRanges[i].aspectMask;

      if (image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         /* Separate stencil: each aspect a fill of its plane */
         const uint32_t all[4] = { ~0u, ~0u, ~0u, ~0u };
         if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            pattern[0] = fui(value->depth);
            clear_plane(cmd, image, 0, &pRanges[i], 4, pattern, all);
         }
         if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
            pattern[0] = value->stencil & 0xff;
            clear_plane(cmd, image, 1, &pRanges[i], 1, pattern, all);
         }
         continue;
      } else if (format == PIPE_FORMAT_Z16_UNORM) {
         util_format_pack_z_float(format, pattern, &value->depth, 1);
         mask[0] = 0xffff;
      } else if (format == PIPE_FORMAT_Z32_FLOAT) {
         pattern[0] = fui(value->depth);
         mask[0] = 0xffffffff;
      } else {
         /* Z24S8: depth in the low 24 bits, stencil in the top byte */
         if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            /* in double: 0xffffff + 0.5 rounds up to 2^24 as a float */
            pattern[0] |= (uint32_t)(CLAMP(value->depth, 0.0f, 1.0f) *
                                     (double)0xffffff + 0.5);
            mask[0] |= 0x00ffffff;
         }
         if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
            pattern[0] |= (value->stencil & 0xff) << 24;
            mask[0] |= 0xff000000;
         }
      }
      clear_subresources(cmd, image, &pRanges[i],
                         util_format_get_blocksize(image->layout.format),
                         pattern, mask);
   }
}

#include "fd4vk_gfx.inc"

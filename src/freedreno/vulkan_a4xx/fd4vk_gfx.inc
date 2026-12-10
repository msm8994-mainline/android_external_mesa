
/*
 * Graphics: pipelines, draws and render passes. Draw state is emitted as
 * fd4_emit_state() and fd4_program_emit() do, from the Vulkan dynamic state.
 * Render passes are recorded into their own command stream, which is
 * replayed for every GMEM tile between the tile's loads/clears and its
 * resolves to memory, as fd4_gmem.c does (depth only lives in GMEM on A4xx).
 */

#include "fd4vk_rect_spv.h"
#include "fd4vk_clear_spv.h"
#include "fd4vk_restore_f_spv.h"
#include "fd4vk_restore_u_spv.h"
#include "fd4vk_restore_i_spv.h"
#include "fd4vk_blit_f_spv.h"
#include "fd4vk_blit3d_f_spv.h"
#include "fd4vk_blit_u_spv.h"
#include "fd4vk_blit_i_spv.h"
#include "fd4vk_resolve_f_spv.h"
#include "fd4vk_resolve_u_spv.h"
#include "fd4vk_resolve_i_spv.h"

#define CONDREG(r, val) COND((r) != regid(63, 0), (val))

/* Shaders */

/* gl_ViewIndex: c0.x, set per view by the tile code */
/* MSAA register encodings, from the blob (A4xContext::ValidateMsaaState,
 * A4xBltDevice::HwExecStore): one sample value (0 1x, 1 2x, 2 4x) goes into
 * GRAS_SC_CONTROL bits 8-10, RB_MSAA_CONTROL bits 14-15, RB_RENDER_CONTROL2
 * bits 8-10, 0x2382 bits 0-2 and RB_COPY_CONTROL bits 0-1, and all of them
 * must agree or the GPU hangs. */
static uint32_t
msaa_value(uint32_t samples)
{
   return samples >= 4 ? 2 : samples == 2 ? 1 : 0;
}

static uint32_t
gras_sc_msaa(uint32_t m)
{
   return m ? (m << 8) : A4XX_GRAS_SC_CONTROL_MSAA_DISABLE;
}
#define GRAS_SC_MSAA(m) gras_sc_msaa(m)

static bool
lower_view_index(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct fd4vk_pipeline *pipeline = data;
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   /* Without multiview it is 0 */
   nir_def_replace(&intr->def,
                   pipeline->view_mask
                      ? nir_load_const_ir3(b, 1, 32, nir_imm_int(b, 0), .base = 0)
                      : nir_imm_int(b, 0));
   return true;
}

/* Sample positions of the standard 4x pattern (the A4XX order matches it),
 * for gl_SamplePosition and interpolateAtSample: ir3 would use RGETPOS */
static nir_def *
sample_pos(nir_builder *b, nir_def *id, unsigned samples)
{
   if (samples < 4)
      return nir_imm_vec2(b, 0.5f, 0.5f);
   static const float pos[4][2] = {
      { 0.375f, 0.125f }, { 0.875f, 0.375f }, { 0.125f, 0.625f }, { 0.625f, 0.875f },
   };
   nir_def *r = nir_imm_vec2(b, pos[0][0], pos[0][1]);
   for (unsigned i = 1; i < 4; i++)
      r = nir_bcsel(b, nir_ieq_imm(b, id, i), nir_imm_vec2(b, pos[i][0], pos[i][1]), r);
   return r;
}

/* interpolateAtOffset/AtSample, on the input variables: the value where
 * the pixel's inputs are evaluated plus the offset times its screen space
 * derivatives (ir3's lowering of smooth inputs needs the 1/w at the pixel
 * center, which A4XX doesn't provide). With per-sample shading the inputs
 * are evaluated at the sample (emit_program() switches RB_RENDER_CONTROL2 to
 * the sample barycentrics), so offsets from the pixel center become offsets
 * from the sample. */
static bool
lower_sample_pos(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned samples = (uintptr_t)data & 0xff;
   bool per_sample = (uintptr_t)data >> 8;

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_sample_pos:
      nir_def_replace(&intr->def, sample_pos(b, nir_load_sample_id(b), samples));
      return true;
   case nir_intrinsic_load_frag_coord: {
      /* per-sample shading: at the sample, not the pixel center */
      if (!per_sample)
         return false;
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *xy = nir_fadd(b, nir_ffloor(b, nir_trim_vector(b, &intr->def, 2)),
                             sample_pos(b, nir_load_sample_id(b), samples));
      nir_def *v = nir_vec4(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                            nir_channel(b, &intr->def, 2), nir_channel(b, &intr->def, 3));
      nir_def_rewrite_uses_after(&intr->def, v);
      return true;
   }
   case nir_intrinsic_interp_deref_at_sample:
   case nir_intrinsic_interp_deref_at_offset: {
      /* the offset from the pixel center */
      nir_def *off = intr->intrinsic == nir_intrinsic_interp_deref_at_offset
                        ? intr->src[1].ssa
                        : nir_fadd_imm(b, sample_pos(b, intr->src[1].ssa, samples), -0.5f);
      if (per_sample)
         off = nir_fsub(b, nir_fadd_imm(b, off, 0.5f),
                        sample_pos(b, nir_load_sample_id(b), samples));
      nir_def *v = nir_load_deref(b, nir_src_as_deref(intr->src[0]));
      off = nir_f2fN(b, off, v->bit_size);
      b->shader->info.fs.needs_coarse_quad_helper_invocations = true;
      nir_def *r = nir_ffma(b, nir_channel(b, off, 0), nir_ddx(b, v), v);
      r = nir_ffma(b, nir_channel(b, off, 1), nir_ddy(b, v), r);
      nir_def_replace(&intr->def, r);
      return true;
   }
   default:
      return false;
   }
}

/* Sample-qualified inputs: with per-sample shading the pixel barycentrics
 * are the sample's (the sample ones have no HLSQ register); the pipeline
 * then shades per sample */
static bool
lower_sample_inputs(nir_shader *nir, struct fd4vk_pipeline *pipeline)
{
   bool progress = false;
   nir_foreach_shader_in_variable(var, nir) {
      if (var->data.sample) {
         var->data.sample = false;
         progress = true;
      }
   }
   if (progress && pipeline->raster_samples > 1)
      pipeline->per_sample = true;
   return progress;
}

/* Alpha to coverage, on the output variables before I/O lowering: the
 * lowest round(alpha * samples) samples stay covered, through the FS
 * sample mask output (which the hardware honours) */
static bool
lower_alpha_to_coverage(nir_shader *nir, unsigned samples)
{
   nir_variable *color = nir_find_variable_with_location(nir, nir_var_shader_out,
                                                         FRAG_RESULT_DATA0);
   if (!color || glsl_get_vector_elements(glsl_without_array(color->type)) < 4)
      return false;
   nir_variable *smask = nir_find_variable_with_location(nir, nir_var_shader_out,
                                                         FRAG_RESULT_SAMPLE_MASK);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_def *alpha = nir_fsat(&b, nir_f2f32(&b, nir_channel(&b, nir_load_var(&b, color), 3)));
   nir_def *n = nir_f2i32(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, alpha, samples), 0.5f));
   nir_def *mask = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, -1), n));

   if (smask) {
      nir_deref_instr *d = nir_build_deref_var(&b, smask);
      if (glsl_type_is_array(smask->type))
         d = nir_build_deref_array_imm(&b, d, 0);
      nir_store_deref(&b, d, nir_iand(&b, nir_load_deref(&b, d), mask), 1);
   } else {
      smask = nir_variable_create(nir, nir_var_shader_out, glsl_int_type(), "a2c_mask");
      smask->data.location = FRAG_RESULT_SAMPLE_MASK;
      nir_store_var(&b, smask, mask, 1);
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/* NIR of a graphics stage, lowered like compute shaders plus I/O */
static nir_shader *
gfx_stage_to_nir(struct fd4vk_device *device, struct fd4vk_pipeline *pipeline,
                 const struct vk_pipeline_layout *layout,
                 const VkPipelineShaderStageCreateInfo *stage, VkResult *result)
{
   struct ir3_compiler *compiler = device->pdev->compiler;
   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
   };
   nir_shader *nir;

   *result = vk_pipeline_shader_stage_to_nir(
      &device->vk, 0, stage, &spirv_options,
      ir3_get_compiler_options(compiler), NULL, &nir);
   if (*result != VK_SUCCESS)
      return NULL;

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* gl_PointCoord: a PNTC varying the VPC replaces (VARYING_PS_REPL),
       * before the system value variable turns into load_point_coord */
      const nir_lower_sysvals_to_varyings_options sysvals = {
         .point_coord = true,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals);
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT && pipeline->alpha_to_coverage)
      NIR_PASS(_, nir, lower_alpha_to_coverage, pipeline->raster_samples);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, fd4vk_lower_image_atomic_load,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_device_index,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_view_index,
            nir_metadata_control_flow, pipeline);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_subgroup_trivial,
            nir_metadata_control_flow, NULL);
   /* Before the descriptor lowering: the casts from load_vulkan_descriptor
    * give the UBO loads their range, which lets ir3 move dynamically
    * indexed arrays into the const file instead of ldg loads */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo | nir_var_mem_ubo,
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
   /* Input attachments become texel fetches before the descriptor derefs
    * are lowered (else they turn into storage image loads) */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const nir_input_attachment_options att = {
         .use_fragcoord_sysval = true,
         .use_layer_id_sysval = false,
      };
      NIR_PASS(_, nir, nir_lower_input_attachments, &att);
   }
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr, layout);
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex_deref,
            nir_metadata_control_flow, pipeline);
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex_ms,
            nir_metadata_control_flow, NULL);
   fd4vk_lower_gather_offsets(nir);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_image_deref,
            nir_metadata_control_flow, pipeline);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_uniform | nir_var_image,
            NULL);

   ir3_nir_lower_io_vars_to_temporaries(nir);
   nir_assign_io_var_locations(nir, nir_var_shader_in, &nir->num_inputs,
                               nir->info.stage);
   nir_assign_io_var_locations(nir, nir_var_shader_out, &nir->num_outputs,
                               nir->info.stage);

   nir->info.num_ubos = pipeline->ubo_count;
   nir->info.num_ssbos = pipeline->ssbo_count;
   nir->info.num_textures = pipeline->tex_count;
   nir->info.num_images = pipeline->img_count;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      bool per_sample = pipeline->raster_samples > 1 &&
                        (pipeline->per_sample || nir->info.fs.uses_sample_shading);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_sample_pos,
               nir_metadata_control_flow,
               (void *)(uintptr_t)(MAX2(pipeline->raster_samples, 1) |
                                   (per_sample << 8)));
      NIR_PASS(_, nir, lower_sample_inputs, pipeline);
   }

   struct ir3_shader_nir_options nir_options = { 0 };
   ir3_finalize_nir(compiler, &nir_options, nir);
   return nir;
}

/* An empty fragment shader for pipelines without one */
static nir_shader *
empty_fs(struct fd4vk_device *device)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, ir3_get_compiler_options(device->pdev->compiler),
      "fd4vk empty fs");
   struct ir3_shader_nir_options nir_options = { 0 };
   ir3_finalize_nir(device->pdev->compiler, &nir_options, b.shader);
   return b.shader;
}

/* VS and FS share the 128 units (of 4 vec4) of the const file */
static bool
gfx_constlen_fits(const struct ir3_shader_variant *vs,
                  const struct ir3_shader_variant *fs)
{
   return DIV_ROUND_UP(vs->constlen, 4) + DIV_ROUND_UP(fs->constlen, 4) <= 128;
}

static struct ir3_shader_variant *
gfx_variant(struct fd4vk_device *device, struct ir3_shader *shader,
            const struct ir3_shader_key *key)
{
   bool created;
   struct ir3_shader_variant *v =
      ir3_shader_get_variant(shader, key, false, false, &created);
   if (v && !fd4vk_variant_upload(device, v))
      return NULL;
   /* The binning pass variant of a VS; without it, passes are not binned */
   if (v && v->binning && !device->no_binning)
      fd4vk_variant_upload(device, v->binning);
   return v;
}

/* Compile the stages of a graphics pipeline; mapping and push constants
 * come from the layout, as for compute */
static VkResult
gfx_pipeline_compile(struct fd4vk_device *device,
                     struct fd4vk_pipeline *pipeline,
                     struct vk_pipeline_layout *layout,
                     const VkPipelineShaderStageCreateInfo *vs_info,
                     const VkPipelineShaderStageCreateInfo *fs_info,
                     const VkPipelineMultisampleStateCreateInfo *ms)
{
   struct ir3_compiler *compiler = device->pdev->compiler;
   struct ir3_shader_options options;
   VkResult result = VK_SUCCESS;

   pipeline->is_graphics = true;
   pipeline_layout_init(pipeline, layout, compiler, &options);
   pipeline->raster_samples = ms ? ms->rasterizationSamples : 1;
   pipeline->alpha_to_coverage = ms && ms->alphaToCoverageEnable;
   pipeline->per_sample = ms && ms->sampleShadingEnable &&
                          ms->minSampleShading * pipeline->raster_samples > 1.0f;

   nir_shader *vs = gfx_stage_to_nir(device, pipeline, layout, vs_info, &result);
   if (!vs)
      return result;
   pipeline->vs_writes_memory = vs->info.writes_memory;
   nir_shader *fs = fs_info ? gfx_stage_to_nir(device, pipeline, layout, fs_info, &result)
                            : empty_fs(device);
   if (!fs) {
      ralloc_free(vs);
      return result;
   }

   pipeline->vs_shader = ir3_shader_from_nir(compiler, vs, &options, NULL);
   pipeline->fs_shader = ir3_shader_from_nir(compiler, fs, &options, NULL);

   struct ir3_shader_key key = { 0 };
   pipeline->vs = gfx_variant(device, pipeline->vs_shader, &key);
   pipeline->fs = gfx_variant(device, pipeline->fs_shader, &key);
   if (!pipeline->vs || !pipeline->fs)
      return vk_error(device, VK_ERROR_UNKNOWN);
   if (!gfx_constlen_fits(pipeline->vs, pipeline->fs)) {
      key.safe_constlen = true;
      pipeline->safe_constlen = true;
      pipeline->vs = gfx_variant(device, pipeline->vs_shader, &key);
      pipeline->fs = gfx_variant(device, pipeline->fs_shader, &key);
      if (!pipeline->vs || !pipeline->fs)
         return vk_error(device, VK_ERROR_UNKNOWN);
   }

   pipeline->uses_tg4 = pipeline->vs->tg4.count || pipeline->fs->tg4.count;
   pipeline->is_graphics = true;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
fd4vk_CreateGraphicsPipelines(VkDevice _device, VkPipelineCache cache,
                              uint32_t count,
                              const VkGraphicsPipelineCreateInfo *pCreateInfos,
                              const VkAllocationCallbacks *pAllocator,
                              VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(fd4vk_device, device, _device);
   VkResult result = VK_SUCCESS, compile_required = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   for (uint32_t i = 0; i < count; i++) {
      const VkGraphicsPipelineCreateInfo *ci = &pCreateInfos[i];
      VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);
      /* pipelineCreationCacheControl: without a pipeline cache every
       * pipeline needs compiling */
      if (ci->flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         compile_required = VK_PIPELINE_COMPILE_REQUIRED;
         if (ci->flags & VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT)
            break;
         continue;
      }
      const VkPipelineShaderStageCreateInfo *vs = NULL, *fs = NULL;

      for (uint32_t s = 0; s < ci->stageCount; s++) {
         if (ci->pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
            vs = &ci->pStages[s];
         else if (ci->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            fs = &ci->pStages[s];
      }
      if (!vs) {
         result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
         break;
      }

      struct fd4vk_pipeline *pipeline =
         vk_object_zalloc(&device->vk, pAllocator, sizeof(*pipeline),
                          VK_OBJECT_TYPE_PIPELINE);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }

      struct vk_graphics_pipeline_all_state all;
      struct vk_graphics_pipeline_state state = { 0 };
      result = vk_graphics_pipeline_state_fill(&device->vk, &state, ci, NULL,
                                               0, &all, NULL, 0, NULL);
      if (result == VK_SUCCESS) {
         pipeline->view_mask = state.rp ? state.rp->view_mask : 0;
         result = gfx_pipeline_compile(device, pipeline, layout, vs, fs,
                                       ci->pMultisampleState);
      }
      if (result != VK_SUCCESS) {
         fd4vk_DestroyPipeline(_device, fd4vk_pipeline_to_handle(pipeline),
                               pAllocator);
         break;
      }

      vk_dynamic_graphics_state_init(&pipeline->dyn);
      pipeline->dyn.vi = &pipeline->vi;
      pipeline->dyn.ms.sample_locations = &pipeline->sl;
      vk_dynamic_graphics_state_fill(&pipeline->dyn, &state);

      pPipelines[i] = fd4vk_pipeline_to_handle(pipeline);
   }

   return result != VK_SUCCESS ? result : compile_required;
}

void
fd4vk_cmd_bind_graphics_pipeline(struct fd4vk_cmd_buffer *cmd,
                                 struct fd4vk_pipeline *pipeline)
{
   cmd->gfx.pipeline = pipeline;
   vk_cmd_set_dynamic_graphics_state(&cmd->vk, &pipeline->dyn);
}

/* Vertex and index buffers */

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer,
                            uint32_t firstBinding, uint32_t bindingCount,
                            const VkBuffer *pBuffers,
                            const VkDeviceSize *pOffsets,
                            const VkDeviceSize *pSizes,
                            const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);

   if (pStrides)
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount,
                                        pStrides);

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(fd4vk_buffer, buffer, pBuffers[i]);
      uint32_t b = firstBinding + i;

      if (!buffer) {
         cmd->gfx_state.vb[b].bo = NULL;
         continue;
      }
      cmd->gfx_state.vb[b].bo = buffer->mem->bo;
      cmd->gfx_state.vb[b].offset = buffer->offset + pOffsets[i];
      cmd->gfx_state.vb[b].size = vk_buffer_range(
         &buffer->vk, pOffsets[i], pSizes ? pSizes[i] : VK_WHOLE_SIZE);
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdBindIndexBuffer2KHR(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                             VkDeviceSize offset, VkDeviceSize size,
                             VkIndexType indexType)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, _buffer);

   cmd->gfx_state.ib.bo = buffer ? buffer->mem->bo : NULL;
   cmd->gfx_state.ib.offset = buffer ? buffer->offset + offset : 0;
   cmd->gfx_state.ib.size = buffer ? vk_buffer_range(&buffer->vk, offset, size) : 0;
   cmd->gfx_state.ib.index_size = vk_index_type_to_bytes(indexType);
}

/* Program, as fd4_program_emit() */

struct fd4vk_mrt {
   enum pipe_format format; /* PIPE_FORMAT_NONE: unused */
   bool decode_srgb;
};

static void
emit_shader_preload(struct fd_ringbuffer *ring, const struct ir3_shader_variant *v,
                    enum a4xx_state_block sb)
{
   OUT_PKT3(ring, CP_LOAD_STATE4, 2);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                     CP_LOAD_STATE4_0_NUM_UNIT(v->instrlen));
   OUT_RELOC(ring, v->bo, 0, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER), 0);
}

/* Binning pass: vs is the binning variant and fs this empty one, as
 * fd4_program_emit() with binning_pass */
static const struct ir3_shader_variant binning_fs;

static void
emit_program_impl(struct fd_ringbuffer *ring, const struct ir3_shader_variant *vs,
                  const struct ir3_shader_variant *fs, uint32_t nr,
                  const struct fd4vk_mrt *mrts, bool flat_shade, uint32_t msaa,
                  bool per_sample, bool binning)
{
   enum { VS, FS };
   uint32_t constlen[2], constoff[2], instrlen[2], instroff[2];
   uint32_t color_regid[8];
   enum a3xx_threadsize fssz = fs->info.double_threadsize ? FOUR_QUADS : TWO_QUADS;

   instrlen[VS] = vs->instrlen;
   instrlen[FS] = fs->instrlen;
   if (instrlen[VS] + instrlen[FS] > 64) {
      if (instrlen[FS] < 64)
         instrlen[VS] = 0;
      else if (instrlen[VS] < 64)
         instrlen[FS] = 0;
      else
         instrlen[VS] = instrlen[FS] = 0;
   }
   /* Const file split in units of 4 vec4: the blob's 66/62, unless a
    * shader needs more (ir3 may use up to 512 vec4 per stage) */
   uint32_t vs_units = DIV_ROUND_UP(vs->constlen, 4);
   uint32_t fs_units = DIV_ROUND_UP(fs->constlen, 4);
   constlen[VS] = vs_units <= 66 && fs_units <= 62 ? 66 : MIN2(vs_units, 128);
   constlen[FS] = 128 - constlen[VS];
   instroff[VS] = 0;
   constoff[VS] = 0;
   instroff[FS] = 64 - instrlen[FS];
   constoff[FS] = constlen[VS];

   uint32_t pos_regid = ir3_find_output_regid(vs, VARYING_SLOT_POS);
   if (pos_regid == regid(63, 0))
      pos_regid = regid(0, 0);
   uint32_t posz_regid = ir3_find_output_regid(fs, FRAG_RESULT_DEPTH);
   uint32_t psize_regid = ir3_find_output_regid(vs, VARYING_SLOT_PSIZ);
   for (unsigned i = 0; i < 8; i++)
      color_regid[i] = ir3_find_output_regid(fs, FRAG_RESULT_DATA0 + i);

   uint32_t samp_id_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   uint32_t samp_mask_regid =
      ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
   uint32_t face_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   uint32_t coord_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
   uint32_t zwcoord_regid =
      coord_regid == regid(63, 0) ? regid(63, 0) : coord_regid + 2;
   uint32_t ij_regid[IJ_COUNT];
   for (unsigned i = 0; i < IJ_COUNT; i++)
      ij_regid[i] =
         ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);

   OUT_PKT0(ring, REG_A4XX_HLSQ_UPDATE_CONTROL, 1);
   OUT_RING(ring, 0x00000003);

   OUT_PKT0(ring, REG_A4XX_HLSQ_CONTROL_0_REG, 5);
   OUT_RING(ring, A4XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(fssz) |
                     A4XX_HLSQ_CONTROL_0_REG_CONSTMODE(1) |
                     A4XX_HLSQ_CONTROL_0_REG_FSSUPERTHREADENABLE |
                     A4XX_HLSQ_CONTROL_0_REG_SPSHADERRESTART |
                     A4XX_HLSQ_CONTROL_0_REG_SPCONSTFULLUPDATE);
   OUT_RING(ring, A4XX_HLSQ_CONTROL_1_REG_VSTHREADSIZE(TWO_QUADS) |
                     A4XX_HLSQ_CONTROL_1_REG_VSSUPERTHREADENABLE |
                     A4XX_HLSQ_CONTROL_1_REG_COORDREGID(coord_regid) |
                     A4XX_HLSQ_CONTROL_1_REG_ZWCOORDREGID(zwcoord_regid));
   OUT_RING(ring, A4XX_HLSQ_CONTROL_2_REG_PRIMALLOCTHRESHOLD(63) |
                     A4XX_HLSQ_CONTROL_2_REG_SAMPLEID_REGID(samp_id_regid) |
                     A4XX_HLSQ_CONTROL_2_REG_SAMPLEMASK_REGID(samp_mask_regid) |
                     A4XX_HLSQ_CONTROL_2_REG_FACEREGID(face_regid));
   /* Per-sample shading: RB_RENDER_CONTROL2 below switches the pixel and
    * centroid barycentrics to the sample ones, which HLSQ delivers through
    * HLSQ_CONTROL_4_REG */
   const bool sample_ij = msaa && (per_sample || fs->sample_shading);
   uint32_t persp_sample = regid(63, 0), linear_sample = regid(63, 0);
   if (sample_ij) {
      persp_sample = ij_regid[IJ_PERSP_PIXEL] != regid(63, 0)
                        ? ij_regid[IJ_PERSP_PIXEL] : ij_regid[IJ_PERSP_CENTROID];
      linear_sample = ij_regid[IJ_LINEAR_PIXEL] != regid(63, 0)
                         ? ij_regid[IJ_LINEAR_PIXEL] : ij_regid[IJ_LINEAR_CENTROID];
   }
   OUT_RING(ring,
            A4XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL(sample_ij ? regid(63, 0) : ij_regid[IJ_PERSP_PIXEL]) |
               A4XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL(sample_ij ? regid(63, 0) : ij_regid[IJ_LINEAR_PIXEL]) |
               A4XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(sample_ij ? regid(63, 0) : ij_regid[IJ_PERSP_CENTROID]) |
               A4XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_CENTROID(sample_ij ? regid(63, 0) : ij_regid[IJ_LINEAR_CENTROID]));
   OUT_RING(ring, 0x00fc0000 |
                     A4XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE(persp_sample) |
                     A4XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE(linear_sample));

   OUT_PKT0(ring, REG_A4XX_HLSQ_VS_CONTROL_REG, 5);
   OUT_RING(ring, A4XX_HLSQ_VS_CONTROL_REG_CONSTLENGTH(constlen[VS]) |
                     A4XX_HLSQ_VS_CONTROL_REG_CONSTOBJECTOFFSET(constoff[VS]) |
                     COND(vs->has_ssbo, A4XX_HLSQ_VS_CONTROL_REG_SSBO_ENABLE) |
                     A4XX_HLSQ_VS_CONTROL_REG_ENABLED |
                     A4XX_HLSQ_VS_CONTROL_REG_INSTRLENGTH(instrlen[VS]) |
                     A4XX_HLSQ_VS_CONTROL_REG_SHADEROBJOFFSET(instroff[VS]));
   OUT_RING(ring, A4XX_HLSQ_FS_CONTROL_REG_CONSTLENGTH(constlen[FS]) |
                     A4XX_HLSQ_FS_CONTROL_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                     COND(fs->has_ssbo, A4XX_HLSQ_FS_CONTROL_REG_SSBO_ENABLE) |
                     A4XX_HLSQ_FS_CONTROL_REG_ENABLED |
                     A4XX_HLSQ_FS_CONTROL_REG_INSTRLENGTH(instrlen[FS]) |
                     A4XX_HLSQ_FS_CONTROL_REG_SHADEROBJOFFSET(instroff[FS]));
   OUT_RING(ring, A4XX_HLSQ_HS_CONTROL_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                     A4XX_HLSQ_HS_CONTROL_REG_SHADEROBJOFFSET(instroff[FS]));
   OUT_RING(ring, A4XX_HLSQ_DS_CONTROL_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                     A4XX_HLSQ_DS_CONTROL_REG_SHADEROBJOFFSET(instroff[FS]));
   OUT_RING(ring, A4XX_HLSQ_GS_CONTROL_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                     A4XX_HLSQ_GS_CONTROL_REG_SHADEROBJOFFSET(instroff[FS]));

   OUT_PKT0(ring, REG_A4XX_SP_SP_CTRL_REG, 1);
   OUT_RING(ring, 0x140010 | COND(binning, A4XX_SP_SP_CTRL_REG_BINNING_PASS));

   OUT_PKT0(ring, REG_A4XX_SP_INSTR_CACHE_CTRL, 1);
   OUT_RING(ring, 0x7f |
                     COND(instrlen[VS], A4XX_SP_INSTR_CACHE_CTRL_VS_BUFFER) |
                     COND(instrlen[FS], A4XX_SP_INSTR_CACHE_CTRL_FS_BUFFER) |
                     COND(instrlen[VS] && instrlen[FS],
                          A4XX_SP_INSTR_CACHE_CTRL_INSTR_BUFFER));

   OUT_PKT0(ring, REG_A4XX_SP_VS_LENGTH_REG, 1);
   OUT_RING(ring, vs->instrlen);

   OUT_PKT0(ring, REG_A4XX_SP_VS_CTRL_REG0, 3);
   OUT_RING(ring, A4XX_SP_VS_CTRL_REG0_THREADMODE(MULTI) |
                     A4XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT(vs->info.max_half_reg + 1) |
                     A4XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT(vs->info.max_reg + 1) |
                     A4XX_SP_VS_CTRL_REG0_INOUTREGOVERLAP(0) |
                     A4XX_SP_VS_CTRL_REG0_THREADSIZE(TWO_QUADS) |
                     A4XX_SP_VS_CTRL_REG0_SUPERTHREADMODE |
                     COND(vs->need_pixlod, A4XX_SP_VS_CTRL_REG0_PIXLODENABLE));
   OUT_RING(ring, A4XX_SP_VS_CTRL_REG1_CONSTLENGTH(constlen[VS]) |
                     A4XX_SP_VS_CTRL_REG1_INITIALOUTSTANDING(vs->total_in));
   OUT_RING(ring, A4XX_SP_VS_PARAM_REG_POSREGID(pos_regid) |
                     A4XX_SP_VS_PARAM_REG_PSIZEREGID(psize_regid) |
                     A4XX_SP_VS_PARAM_REG_TOTALVSOUTVAR(fs->varying_in));

   struct ir3_shader_linkage l = { 0 };
   ir3_link_shaders(&l, vs, fs, false);

   for (unsigned i = 0, j = 0; i < 16 && j < l.cnt; i++) {
      uint32_t reg = 0;
      OUT_PKT0(ring, REG_A4XX_SP_VS_OUT_REG(i), 1);
      reg |= A4XX_SP_VS_OUT_REG_A_REGID(l.var[j].regid);
      reg |= A4XX_SP_VS_OUT_REG_A_COMPMASK(l.var[j].compmask);
      j++;
      reg |= A4XX_SP_VS_OUT_REG_B_REGID(l.var[j].regid);
      reg |= A4XX_SP_VS_OUT_REG_B_COMPMASK(l.var[j].compmask);
      j++;
      OUT_RING(ring, reg);
   }

   for (unsigned i = 0, j = 0; i < 8 && j < l.cnt; i++) {
      uint32_t reg = 0;
      OUT_PKT0(ring, REG_A4XX_SP_VS_VPC_DST_REG(i), 1);
      reg |= A4XX_SP_VS_VPC_DST_REG_OUTLOC0(l.var[j++].loc + 8);
      reg |= A4XX_SP_VS_VPC_DST_REG_OUTLOC1(l.var[j++].loc + 8);
      reg |= A4XX_SP_VS_VPC_DST_REG_OUTLOC2(l.var[j++].loc + 8);
      reg |= A4XX_SP_VS_VPC_DST_REG_OUTLOC3(l.var[j++].loc + 8);
      OUT_RING(ring, reg);
   }

   OUT_PKT0(ring, REG_A4XX_SP_VS_OBJ_OFFSET_REG, 2);
   OUT_RING(ring, A4XX_SP_VS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(constoff[VS]) |
                     A4XX_SP_VS_OBJ_OFFSET_REG_SHADEROBJOFFSET(instroff[VS]));
   OUT_RELOC(ring, vs->bo, 0, 0, 0);

   if (binning) {
      OUT_PKT0(ring, REG_A4XX_SP_FS_LENGTH_REG, 1);
      OUT_RING(ring, 0);

      OUT_PKT0(ring, REG_A4XX_SP_FS_CTRL_REG0, 2);
      OUT_RING(ring, A4XX_SP_FS_CTRL_REG0_THREADMODE(MULTI) |
                        A4XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(0) |
                        A4XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(0) |
                        A4XX_SP_FS_CTRL_REG0_INOUTREGOVERLAP(1) |
                        A4XX_SP_FS_CTRL_REG0_THREADSIZE(fssz) |
                        A4XX_SP_FS_CTRL_REG0_SUPERTHREADMODE);
      OUT_RING(ring, A4XX_SP_FS_CTRL_REG1_CONSTLENGTH(constlen[FS]) | 0x80000000);

      OUT_PKT0(ring, REG_A4XX_SP_FS_OBJ_OFFSET_REG, 2);
      OUT_RING(ring, A4XX_SP_FS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                        A4XX_SP_FS_OBJ_OFFSET_REG_SHADEROBJOFFSET(instroff[FS]));
      OUT_RING(ring, 0);
   } else {
      OUT_PKT0(ring, REG_A4XX_SP_FS_LENGTH_REG, 1);
      OUT_RING(ring, fs->instrlen);

      OUT_PKT0(ring, REG_A4XX_SP_FS_CTRL_REG0, 2);
      OUT_RING(ring, A4XX_SP_FS_CTRL_REG0_THREADMODE(MULTI) |
                        COND(fs->total_in > 0, A4XX_SP_FS_CTRL_REG0_VARYING) |
                        A4XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(fs->info.max_half_reg + 1) |
                        A4XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(fs->info.max_reg + 1) |
                        A4XX_SP_FS_CTRL_REG0_INOUTREGOVERLAP(1) |
                        A4XX_SP_FS_CTRL_REG0_THREADSIZE(fssz) |
                        A4XX_SP_FS_CTRL_REG0_SUPERTHREADMODE |
                        COND(fs->need_pixlod, A4XX_SP_FS_CTRL_REG0_PIXLODENABLE));
      OUT_RING(ring, A4XX_SP_FS_CTRL_REG1_CONSTLENGTH(constlen[FS]) | 0x80000000 |
                        COND(fs->frag_face, A4XX_SP_FS_CTRL_REG1_FACENESS) |
                        COND(fs->total_in > 0, A4XX_SP_FS_CTRL_REG1_VARYING) |
                        COND(fs->fragcoord_compmask != 0,
                             A4XX_SP_FS_CTRL_REG1_FRAGCOORD));

      OUT_PKT0(ring, REG_A4XX_SP_FS_OBJ_OFFSET_REG, 2);
      OUT_RING(ring, A4XX_SP_FS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                        A4XX_SP_FS_OBJ_OFFSET_REG_SHADEROBJOFFSET(instroff[FS]));
      OUT_RELOC(ring, fs->bo, 0, 0, 0);
   }

   OUT_PKT0(ring, REG_A4XX_SP_HS_OBJ_OFFSET_REG, 1);
   OUT_RING(ring, A4XX_SP_HS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                     A4XX_SP_HS_OBJ_OFFSET_REG_SHADEROBJOFFSET(instroff[FS]));
   OUT_PKT0(ring, REG_A4XX_SP_DS_OBJ_OFFSET_REG, 1);
   OUT_RING(ring, A4XX_SP_DS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                     A4XX_SP_DS_OBJ_OFFSET_REG_SHADEROBJOFFSET(instroff[FS]));
   OUT_PKT0(ring, REG_A4XX_SP_GS_OBJ_OFFSET_REG, 1);
   OUT_RING(ring, A4XX_SP_GS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(constoff[FS]) |
                     A4XX_SP_GS_OBJ_OFFSET_REG_SHADEROBJOFFSET(instroff[FS]));

   OUT_PKT0(ring, REG_A4XX_GRAS_CNTL, 1);
   OUT_RING(ring, CONDREG(face_regid, A4XX_GRAS_CNTL_IJ_PERSP) |
                     CONDREG(zwcoord_regid, A4XX_GRAS_CNTL_IJ_PERSP) |
                     CONDREG(ij_regid[IJ_PERSP_PIXEL], A4XX_GRAS_CNTL_IJ_PERSP) |
                     CONDREG(ij_regid[IJ_LINEAR_PIXEL], A4XX_GRAS_CNTL_IJ_LINEAR) |
                     CONDREG(ij_regid[IJ_PERSP_CENTROID], A4XX_GRAS_CNTL_IJ_PERSP));

   uint32_t rc2 = (msaa << 8) |
                     CONDREG(ij_regid[IJ_PERSP_PIXEL],
                             A4XX_RB_RENDER_CONTROL2_IJ_PERSP_PIXEL) |
                     CONDREG(ij_regid[IJ_PERSP_CENTROID],
                             A4XX_RB_RENDER_CONTROL2_IJ_PERSP_CENTROID) |
                     CONDREG(ij_regid[IJ_LINEAR_PIXEL], A4XX_RB_RENDER_CONTROL2_SIZE) |
                     CONDREG(samp_id_regid, A4XX_RB_RENDER_CONTROL2_SAMPLEID) |
                     COND(fs->frag_face, A4XX_RB_RENDER_CONTROL2_FACENESS) |
                     CONDREG(samp_mask_regid, A4XX_RB_RENDER_CONTROL2_SAMPLEMASK) |
                     COND(fs->fragcoord_compmask != 0,
                          A4XX_RB_RENDER_CONTROL2_COORD_MASK(fs->fragcoord_compmask));
   /* Sample rate shading (blob A4xContext::ValidateMsaaState): bit 11, and
    * the pixel/centroid barycentrics become per sample */
   if (msaa && (per_sample || fs->sample_shading)) {
      rc2 |= 1u << 11;
      if (rc2 & (A4XX_RB_RENDER_CONTROL2_IJ_PERSP_PIXEL |
                 A4XX_RB_RENDER_CONTROL2_IJ_PERSP_CENTROID)) {
         rc2 &= ~(A4XX_RB_RENDER_CONTROL2_IJ_PERSP_PIXEL |
                  A4XX_RB_RENDER_CONTROL2_IJ_PERSP_CENTROID);
         rc2 |= A4XX_RB_RENDER_CONTROL2_IJ_PERSP_SAMPLE;
      }
      if (rc2 & (A4XX_RB_RENDER_CONTROL2_SIZE | (1u << 16))) {
         rc2 &= ~(A4XX_RB_RENDER_CONTROL2_SIZE | (1u << 16));
         rc2 |= 1u << 17;
      }
   }
   OUT_PKT0(ring, REG_A4XX_RB_RENDER_CONTROL2, 1);
   OUT_RING(ring, rc2);

   OUT_PKT0(ring, REG_A4XX_RB_FS_OUTPUT_REG, 1);
   /* bit 4 here and bit 6 of SP_FS_OUTPUT_REG: the FS writes the sample
    * mask (blob A4xContext::ValidateFsFboLinkage) */
   OUT_RING(ring, A4XX_RB_FS_OUTPUT_REG_MRT(nr) |
                     COND(fs->writes_pos, A4XX_RB_FS_OUTPUT_REG_FRAG_WRITES_Z) |
                     COND(fs->writes_smask, 0x10));

   OUT_PKT0(ring, REG_A4XX_SP_FS_OUTPUT_REG, 1);
   OUT_RING(ring, A4XX_SP_FS_OUTPUT_REG_MRT(nr) |
                     COND(fs->writes_pos, A4XX_SP_FS_OUTPUT_REG_DEPTH_ENABLE) |
                     A4XX_SP_FS_OUTPUT_REG_DEPTH_REGID(posz_regid) |
                     COND(fs->writes_smask, 0x40) |
                     A4XX_SP_FS_OUTPUT_REG_SAMPLEMASK_REGID(
                        ir3_find_output_regid(fs, FRAG_RESULT_SAMPLE_MASK)));

   OUT_PKT0(ring, REG_A4XX_SP_FS_MRT_REG(0), 8);
   for (unsigned i = 0; i < 8; i++) {
      enum pipe_format f = i < nr ? mrts[i].format : PIPE_FORMAT_NONE;
      enum a4xx_color_fmt format = f ? fd4_pipe2color(f) : 0;
      bool srgb = f && mrts[i].decode_srgb && util_format_is_srgb(f);
      bool uint = f && util_format_is_pure_uint(f);
      bool sint = f && util_format_is_pure_sint(f);
      OUT_RING(ring, A4XX_SP_FS_MRT_REG_REGID(color_regid[i]) |
                        A4XX_SP_FS_MRT_REG_MRTFORMAT(format) |
                        COND(srgb, A4XX_SP_FS_MRT_REG_COLOR_SRGB) |
                        COND(uint, A4XX_SP_FS_MRT_REG_COLOR_UINT) |
                        COND(sint, A4XX_SP_FS_MRT_REG_COLOR_SINT) |
                        COND(color_regid[i] & HALF_REG_ID,
                             A4XX_SP_FS_MRT_REG_HALF_PRECISION));
   }

   if (binning) {
      OUT_PKT0(ring, REG_A4XX_VPC_ATTR, 2);
      OUT_RING(ring, A4XX_VPC_ATTR_THRDASSIGN(1) | 0x40000000 |
                        COND(vs->writes_psize, A4XX_VPC_ATTR_PSIZE));
      OUT_RING(ring, 0);
      if (instrlen[VS])
         emit_shader_preload(ring, vs, SB4_VS_SHADER);
      return;
   }

   uint32_t vinterp[8] = { 0 }, vpsrepl[8] = { 0 };
   for (int j = -1; (j = ir3_next_varying(fs, j)) < (int)fs->inputs_count;) {
      unsigned compmask = fs->inputs[j].compmask;
      uint32_t loc = fs->inputs[j].inloc;

      if (fs->inputs[j].flat || (fs->inputs[j].rasterflat && flat_shade)) {
         for (unsigned i = 0; i < 4; i++) {
            if (compmask & (1 << i)) {
               vinterp[loc / 16] |= 1 << ((loc % 16) * 2);
               loc++;
            }
         }
      }

      /* Point coordinate, upper left origin: two 2-bit fields per
       * component, 01 -> S, 10 -> T (11 would be 1 - T) */
      if (fs->inputs[j].slot == VARYING_SLOT_PNTC) {
         const unsigned mask = 0b1001;
         loc = fs->inputs[j].inloc;
         if (compmask & 0x1) {
            vpsrepl[loc / 16] |= ((mask >> 0) & 0x3) << ((loc % 16) * 2);
            loc++;
         }
         if (compmask & 0x2) {
            vpsrepl[loc / 16] |= ((mask >> 2) & 0x3) << ((loc % 16) * 2);
            loc++;
         }
      }
   }

   OUT_PKT0(ring, REG_A4XX_VPC_ATTR, 2);
   OUT_RING(ring, A4XX_VPC_ATTR_TOTALATTR(fs->total_in) |
                     A4XX_VPC_ATTR_THRDASSIGN(1) |
                     COND(fs->total_in > 0, A4XX_VPC_ATTR_ENABLE) | 0x40000000 |
                     COND(vs->writes_psize, A4XX_VPC_ATTR_PSIZE));
   OUT_RING(ring, A4XX_VPC_PACK_NUMFPNONPOSVAR(fs->total_in) |
                     A4XX_VPC_PACK_NUMNONPOSVSVAR(fs->total_in));

   OUT_PKT0(ring, REG_A4XX_VPC_VARYING_INTERP_MODE(0), 8);
   for (unsigned i = 0; i < 8; i++)
      OUT_RING(ring, vinterp[i]);
   OUT_PKT0(ring, REG_A4XX_VPC_VARYING_PS_REPL_MODE(0), 8);
   for (unsigned i = 0; i < 8; i++)
      OUT_RING(ring, vpsrepl[i]);

   if (instrlen[VS])
      emit_shader_preload(ring, vs, SB4_VS_SHADER);
   if (instrlen[FS])
      emit_shader_preload(ring, fs, SB4_FS_SHADER);
}

static void
emit_program(struct fd_ringbuffer *ring, const struct ir3_shader_variant *vs,
             const struct ir3_shader_variant *fs, uint32_t nr,
             const struct fd4vk_mrt *mrts, bool flat_shade, uint32_t msaa,
             bool per_sample)
{
   emit_program_impl(ring, vs, fs, nr, mrts, flat_shade, msaa, per_sample, false);
}

/* Draw-time state */

/* Default state for graphics, as fd4_emit_restore() */
static void
emit_gfx_restore(struct fd_ringbuffer *ring, struct fd4vk_device *device)
{
   OUT_PKT0(ring, REG_A4XX_SP_VS_PVT_MEM_PARAM, 2);
   OUT_RING(ring, 0x08000001);
   OUT_RELOC(ring, device->pvt_bo, 0, 0, 0);
   OUT_PKT0(ring, REG_A4XX_SP_FS_PVT_MEM_PARAM, 2);
   OUT_RING(ring, 0x08000001);
   OUT_RELOC(ring, device->pvt_bo, 0x2000, 0, 0);

   /* VSC state, as update_vsc_pipe(); no binning, but it must be valid */
   OUT_PKT0(ring, REG_A4XX_VSC_SIZE_ADDRESS, 1);
   OUT_RELOC(ring, device->vsc_bo, 0, 0, 0);
   OUT_PKT0(ring, REG_A4XX_VSC_PIPE_CONFIG_REG(0), 8);
   for (unsigned i = 0; i < 8; i++)
      OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_VSC_PIPE_DATA_ADDRESS_REG(0), 8);
   for (unsigned i = 0; i < 8; i++)
      OUT_RELOC(ring, device->vsc_bo, 0x1000 * (i + 1), 0, 0);
   OUT_PKT0(ring, REG_A4XX_VSC_PIPE_DATA_LENGTH_REG(0), 8);
   for (unsigned i = 0; i < 8; i++)
      OUT_RING(ring, 0x1000 - 32);

   OUT_PKT0(ring, REG_A4XX_RB_BLEND_RED, 4);
   OUT_RING(ring, A4XX_RB_BLEND_RED_UINT(0) | A4XX_RB_BLEND_RED_FLOAT(0.0f));
   OUT_RING(ring, A4XX_RB_BLEND_GREEN_UINT(0) | A4XX_RB_BLEND_GREEN_FLOAT(0.0f));
   OUT_RING(ring, A4XX_RB_BLEND_BLUE_UINT(0) | A4XX_RB_BLEND_BLUE_FLOAT(0.0f));
   OUT_RING(ring, A4XX_RB_BLEND_ALPHA_UINT(0x7fff) | A4XX_RB_BLEND_ALPHA_FLOAT(1.0f));

   static const uint32_t zero_regs[] = {
      REG_A4XX_UNKNOWN_2152, REG_A4XX_UNKNOWN_2153, REG_A4XX_UNKNOWN_2154,
      REG_A4XX_UNKNOWN_2155, REG_A4XX_UNKNOWN_2156, REG_A4XX_UNKNOWN_2157,
      REG_A4XX_PC_GS_PARAM, REG_A4XX_PC_HS_PARAM, REG_A4XX_UNKNOWN_22D7,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(zero_regs); i++) {
      OUT_PKT0(ring, zero_regs[i], 1);
      OUT_RING(ring, 0);
   }
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_21C3, 1);
   OUT_RING(ring, 0x0000001d);
   OUT_PKT0(ring, REG_A4XX_UNKNOWN_21E6, 1);
   OUT_RING(ring, 0x00000001);

   OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
   OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
                     A4XX_GRAS_SC_CONTROL_MSAA_DISABLE |
                     A4XX_GRAS_SC_CONTROL_MSAA_SAMPLES(MSAA_ONE) |
                     A4XX_GRAS_SC_CONTROL_RASTER_MODE(0));
   OUT_PKT0(ring, REG_A4XX_RB_MSAA_CONTROL, 1);
   OUT_RING(ring, A4XX_RB_MSAA_CONTROL_DISABLE |
                     A4XX_RB_MSAA_CONTROL_SAMPLES(MSAA_ONE));
   OUT_PKT0(ring, REG_A4XX_GRAS_CL_GB_CLIP_ADJ, 1);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_RB_ALPHA_CONTROL, 1);
   OUT_RING(ring, A4XX_RB_ALPHA_CONTROL_ALPHA_TEST_FUNC(FUNC_ALWAYS));
   OUT_PKT0(ring, REG_A4XX_RB_FS_OUTPUT, 1);
   OUT_RING(ring, A4XX_RB_FS_OUTPUT_SAMPLE_MASK(0xffff));
   OUT_PKT0(ring, REG_A4XX_GRAS_ALPHA_CONTROL, 1);
   OUT_RING(ring, 0);
}

static enum adreno_rb_blend_factor
blend_factor(VkBlendFactor f)
{
   switch (f) {
   case VK_BLEND_FACTOR_ZERO: return FACTOR_ZERO;
   case VK_BLEND_FACTOR_ONE: return FACTOR_ONE;
   case VK_BLEND_FACTOR_SRC_COLOR: return FACTOR_SRC_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return FACTOR_ONE_MINUS_SRC_COLOR;
   case VK_BLEND_FACTOR_DST_COLOR: return FACTOR_DST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return FACTOR_ONE_MINUS_DST_COLOR;
   case VK_BLEND_FACTOR_SRC_ALPHA: return FACTOR_SRC_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return FACTOR_ONE_MINUS_SRC_ALPHA;
   case VK_BLEND_FACTOR_DST_ALPHA: return FACTOR_DST_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return FACTOR_ONE_MINUS_DST_ALPHA;
   case VK_BLEND_FACTOR_CONSTANT_COLOR: return FACTOR_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return FACTOR_ONE_MINUS_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA: return FACTOR_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA: return FACTOR_ONE_MINUS_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return FACTOR_SRC_ALPHA_SATURATE;
   case VK_BLEND_FACTOR_SRC1_COLOR: return FACTOR_SRC1_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: return FACTOR_ONE_MINUS_SRC1_COLOR;
   case VK_BLEND_FACTOR_SRC1_ALPHA: return FACTOR_SRC1_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return FACTOR_ONE_MINUS_SRC1_ALPHA;
   default: return FACTOR_ONE;
   }
}

static enum a3xx_rb_blend_opcode
blend_op(VkBlendOp op)
{
   switch (op) {
   case VK_BLEND_OP_SUBTRACT: return BLEND_SRC_MINUS_DST;
   case VK_BLEND_OP_REVERSE_SUBTRACT: return BLEND_DST_MINUS_SRC;
   case VK_BLEND_OP_MIN: return BLEND_MIN_DST_SRC;
   case VK_BLEND_OP_MAX: return BLEND_MAX_DST_SRC;
   default: return BLEND_DST_PLUS_SRC;
   }
}

static enum a3xx_rop_code
rop_code(VkLogicOp op)
{
   static const uint8_t map[] = {
      [VK_LOGIC_OP_CLEAR] = ROP_CLEAR, [VK_LOGIC_OP_AND] = ROP_AND,
      [VK_LOGIC_OP_AND_REVERSE] = ROP_AND_REVERSE, [VK_LOGIC_OP_COPY] = ROP_COPY,
      [VK_LOGIC_OP_AND_INVERTED] = ROP_AND_INVERTED, [VK_LOGIC_OP_NO_OP] = ROP_NOOP,
      [VK_LOGIC_OP_XOR] = ROP_XOR, [VK_LOGIC_OP_OR] = ROP_OR,
      [VK_LOGIC_OP_NOR] = ROP_NOR, [VK_LOGIC_OP_EQUIVALENT] = ROP_EQUIV,
      [VK_LOGIC_OP_INVERT] = ROP_INVERT, [VK_LOGIC_OP_OR_REVERSE] = ROP_OR_REVERSE,
      [VK_LOGIC_OP_COPY_INVERTED] = ROP_COPY_INVERTED,
      [VK_LOGIC_OP_OR_INVERTED] = ROP_OR_INVERTED, [VK_LOGIC_OP_NAND] = ROP_NAND,
      [VK_LOGIC_OP_SET] = ROP_SET,
   };
   return op < ARRAY_SIZE(map) ? map[op] : ROP_COPY;
}

static enum pc_di_primtype
prim_type(VkPrimitiveTopology t)
{
   switch (t) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return DI_PT_POINTLIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return DI_PT_LINELIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return DI_PT_LINESTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return DI_PT_TRILIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return DI_PT_TRISTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return DI_PT_TRIFAN;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: return DI_PT_LINE_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return DI_PT_LINESTRIP_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: return DI_PT_TRI_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: return DI_PT_TRISTRIP_ADJ;
   default: return DI_PT_TRILIST;
   }
}

static enum adreno_pa_su_sc_draw
poly_mode(VkPolygonMode m)
{
   switch (m) {
   case VK_POLYGON_MODE_LINE: return PC_DRAW_LINES;
   case VK_POLYGON_MODE_POINT: return PC_DRAW_POINTS;
   default: return PC_DRAW_TRIANGLES;
   }
}

/* Vertex fetch, as fd4_emit_vertex_bufs() */
static void
emit_vertex_bufs(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
                 const struct ir3_shader_variant *vp)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   unsigned vertex_regid = regid(63, 0), instance_regid = regid(63, 0);
   unsigned vtxcnt_regid = regid(63, 0);
   int32_t last = -1;
   uint32_t total_in = 0, j = 0;

   for (unsigned i = 0; i < vp->inputs_count; i++) {
      if (!vp->inputs[i].compmask)
         continue;
      if (vp->inputs[i].sysval) {
         switch (vp->inputs[i].slot) {
         case SYSTEM_VALUE_VERTEX_ID_ZERO_BASE:
            vertex_regid = vp->inputs[i].regid;
            break;
         case SYSTEM_VALUE_INSTANCE_ID:
            instance_regid = vp->inputs[i].regid;
            break;
         case SYSTEM_VALUE_VERTEX_CNT:
            vtxcnt_regid = vp->inputs[i].regid;
            break;
         default:
            break;
         }
      } else {
         last = i;
      }
   }

   bool sysvals = vertex_regid != regid(63, 0) ||
                  instance_regid != regid(63, 0) ||
                  vtxcnt_regid != regid(63, 0);

   for (int i = 0; i <= last; i++) {
      if (!vp->inputs[i].compmask || vp->inputs[i].sysval)
         continue;

      unsigned loc = vp->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      bool switchnext = i != last || sysvals;
      const struct vk_vertex_attribute_state *a =
         vi && (vi->attributes_valid & BITFIELD_BIT(loc)) ? &vi->attributes[loc]
                                                          : NULL;
      enum pipe_format pfmt =
         a ? vk_format_to_pipe_format(a->format) : PIPE_FORMAT_R32G32B32A32_FLOAT;
      enum a4xx_vtx_fmt fmt = fd4_pipe2vtx(pfmt);
      uint32_t fs = util_format_get_blocksize(pfmt);
      bool isint = util_format_is_pure_integer(pfmt);
      uint32_t binding = a ? a->binding : 0;
      struct fd_bo *bo = a ? cmd->gfx_state.vb[binding].bo : NULL;
      uint32_t stride = a ? dyn->vi_binding_strides[binding] : 0;
      bool instanced = a && vi->bindings[binding].input_rate ==
                               VK_VERTEX_INPUT_RATE_INSTANCE;
      uint32_t divisor = instanced ? MAX2(vi->bindings[binding].divisor, 1) : 1;
      uint64_t off = a ? cmd->gfx_state.vb[binding].offset + a->offset : 0;
      uint64_t size = 0;

      if (bo && cmd->gfx_state.vb[binding].size > a->offset)
         size = cmd->gfx_state.vb[binding].size - a->offset;
      if (!bo) {
         /* Unbound: fetch zeros from the shader bo */
         bo = vp->bo;
         off = 0;
         stride = 0;
         size = fs;
      }

      OUT_PKT0(ring, REG_A4XX_VFD_FETCH(j), 4);
      OUT_RING(ring, A4XX_VFD_FETCH_INSTR_0_FETCHSIZE(fs - 1) |
                        A4XX_VFD_FETCH_INSTR_0_BUFSTRIDE(stride) |
                        COND(instanced, A4XX_VFD_FETCH_INSTR_0_INSTANCED) |
                        COND(switchnext, A4XX_VFD_FETCH_INSTR_0_SWITCHNEXT));
      OUT_RELOC(ring, bo, off, 0, 0);
      OUT_RING(ring, A4XX_VFD_FETCH_INSTR_2_SIZE(MIN2(size, 0xffffffff)));
      OUT_RING(ring, A4XX_VFD_FETCH_INSTR_3_STEPRATE(divisor));

      OUT_PKT0(ring, REG_A4XX_VFD_DECODE_INSTR(j), 1);
      OUT_RING(ring, A4XX_VFD_DECODE_INSTR_CONSTFILL |
                        A4XX_VFD_DECODE_INSTR_WRITEMASK(vp->inputs[i].compmask) |
                        A4XX_VFD_DECODE_INSTR_FORMAT(fmt) |
                        A4XX_VFD_DECODE_INSTR_SWAP(fd4_pipe2swap(pfmt)) |
                        A4XX_VFD_DECODE_INSTR_REGID(vp->inputs[i].regid) |
                        A4XX_VFD_DECODE_INSTR_SHIFTCNT(fs) |
                        A4XX_VFD_DECODE_INSTR_LASTCOMPVALID |
                        COND(isint, A4XX_VFD_DECODE_INSTR_INT) |
                        COND(switchnext, A4XX_VFD_DECODE_INSTR_SWITCHNEXT));

      total_in += util_bitcount(vp->inputs[i].compmask);
      j++;
   }

   if (last < 0) {
      /* hw doesn't like zero vbos: point at something valid, and land the
       * fetched value in a register no input (e.g. the vertex ID) uses */
      unsigned dummy = regid(vp->info.max_reg, 3);
      if (dummy == vertex_regid || dummy == instance_regid ||
          dummy == vtxcnt_regid)
         dummy = regid(vp->info.max_reg, 2);
      OUT_PKT0(ring, REG_A4XX_VFD_FETCH(0), 4);
      OUT_RING(ring, A4XX_VFD_FETCH_INSTR_0_FETCHSIZE(0) |
                        A4XX_VFD_FETCH_INSTR_0_BUFSTRIDE(0) |
                        COND(sysvals, A4XX_VFD_FETCH_INSTR_0_SWITCHNEXT));
      OUT_RELOC(ring, vp->bo, 0, 0, 0);
      OUT_RING(ring, A4XX_VFD_FETCH_INSTR_2_SIZE(1));
      OUT_RING(ring, A4XX_VFD_FETCH_INSTR_3_STEPRATE(1));

      OUT_PKT0(ring, REG_A4XX_VFD_DECODE_INSTR(0), 1);
      OUT_RING(ring, A4XX_VFD_DECODE_INSTR_CONSTFILL |
                        A4XX_VFD_DECODE_INSTR_WRITEMASK(0x1) |
                        A4XX_VFD_DECODE_INSTR_FORMAT(VFMT4_8_UNORM) |
                        A4XX_VFD_DECODE_INSTR_SWAP(XYZW) |
                        A4XX_VFD_DECODE_INSTR_REGID(dummy) |
                        A4XX_VFD_DECODE_INSTR_SHIFTCNT(1) |
                        A4XX_VFD_DECODE_INSTR_LASTCOMPVALID |
                        COND(sysvals, A4XX_VFD_DECODE_INSTR_SWITCHNEXT));
      total_in = 1;
      j = 1;
   }

   OUT_PKT0(ring, REG_A4XX_VFD_CONTROL_0, 5);
   OUT_RING(ring, A4XX_VFD_CONTROL_0_TOTALATTRTOVS(total_in) | 0xa0000 |
                     A4XX_VFD_CONTROL_0_STRMDECINSTRCNT(j) |
                     A4XX_VFD_CONTROL_0_STRMFETCHINSTRCNT(j));
   OUT_RING(ring, A4XX_VFD_CONTROL_1_MAXSTORAGE(129) |
                     A4XX_VFD_CONTROL_1_REGID4VTX(vertex_regid) |
                     A4XX_VFD_CONTROL_1_REGID4INST(instance_regid));
   OUT_RING(ring, 0x00000000);
   OUT_RING(ring, A4XX_VFD_CONTROL_3_REGID_VTXCNT(vtxcnt_regid));
   OUT_RING(ring, 0x00000000);

   /* cache invalidate, otherwise vertex fetch could see stale contents */
   OUT_PKT0(ring, REG_A4XX_UCHE_INVALIDATE0, 2);
   OUT_RING(ring, 0x00000000);
   OUT_RING(ring, 0x00000012);
}

static uint32_t
depth_bits(enum pipe_format f)
{
   return f == PIPE_FORMAT_NONE ? 24
             : util_format_get_component_bits(f, UTIL_FORMAT_COLORSPACE_ZS, 0);
}

static void
emit_vs_driver_params(struct fd_ringbuffer *ring,
                      const struct ir3_shader_variant *v, uint32_t vtxid_base,
                      uint32_t instid_base, bool indexed)
{
   if (!v->need_driver_params)
      return;

   const struct ir3_const_state *cs = ir3_const_state(v);
   if (!ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_DRIVER_PARAMS,
                             v->constlen))
      return;

   uint32_t offset = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
   struct ir3_driver_params_vs p = {
      .vtxid_base = vtxid_base,
      .instid_base = instid_base,
      .is_indexed_draw = indexed ? ~0u : 0,
   };
   uint32_t size = MIN2(cs->num_driver_params, (v->constlen - offset) * 4);
   size = MIN2(align(size, 4), sizeof(p) / 4);
   if (size)
      emit_const_direct(ring, SB4_VS_SHADER, offset, size, (uint32_t *)&p);
}

/* Driver params of an indirect draw: the draw index from the CPU, the base
 * vertex/instance copied from the indirect command by the CP */
static void
emit_vs_driver_params_indirect(struct fd4vk_cmd_buffer *cmd,
                               struct fd_ringbuffer *ring,
                               const struct ir3_shader_variant *v,
                               struct fd_bo *cmd_bo, uint64_t cmd_off,
                               bool indexed, uint32_t draw_id)
{
   if (!v->need_driver_params)
      return;

   const struct ir3_const_state *cs = ir3_const_state(v);
   if (!ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_DRIVER_PARAMS,
                             v->constlen))
      return;

   uint32_t offset = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
   uint32_t size = MIN2(cs->num_driver_params, (v->constlen - offset) * 4);
   size = MIN2(align(size, 4), sizeof(struct ir3_driver_params_vs) / 4);
   if (!size)
      return;

   struct fd_bo *bo;
   uint32_t boff;
   uint32_t *map = fd4vk_cmd_upload(cmd, size * 4, 64, &bo, &boff);
   if (!map)
      return;
   memset(map, 0, size * 4);
   struct ir3_driver_params_vs *p = (void *)map;
   p->draw_id = draw_id;
   p->is_indexed_draw = indexed ? ~0u : 0;

   /* VkDrawIndirectCommand: firstVertex, firstInstance at dwords 2, 3;
    * VkDrawIndexedIndirectCommand: vertexOffset, firstInstance at 3, 4 */
   const uint32_t first = indexed ? 3 : 2;
   const uint32_t dst[2] = { IR3_DP_VS(vtxid_base), IR3_DP_VS(instid_base) };
   for (uint32_t k = 0; k < 2; k++) {
      if (dst[k] >= size)
         continue;
      OUT_PKT3(ring, CP_MEM_TO_MEM, 3);
      OUT_RING(ring, 0);
      OUT_RELOC(ring, bo, boff + 4 * dst[k], 0, 0);
      OUT_RELOC(ring, cmd_bo, cmd_off + 4 * (first + k), 0, 0);
   }
   OUT_PKT3(ring, CP_WAIT_MEM_WRITES, 1);
   OUT_RING(ring, 0);
   OUT_PKT3(ring, CP_WAIT_FOR_ME, 1);
   OUT_RING(ring, 0);

   OUT_PKT3(ring, CP_LOAD_STATE4, 2);
   OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(offset) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_VS_SHADER) |
                     CP_LOAD_STATE4_0_NUM_UNIT(size / 4));
   OUT_RELOC(ring, bo, boff, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS), 0);
}

/* All state of a draw, as fd4_emit_state() with everything dirty; for the
 * binning pass (binning VS variant, binning_fs) without the FS and color
 * state, as fd4_emit_state() with binning_pass */
static void
emit_draw_state(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
                struct fd4vk_pipeline *pipeline,
                const struct ir3_shader_variant *vp,
                const struct ir3_shader_variant *fp, bool indexed,
                uint32_t vtxid_base, uint32_t instid_base, bool binning)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   struct fd4vk_mrt mrts[FD4VK_MAX_RTS] = { 0 };
   uint32_t nr = g->color_count;

   for (unsigned i = 0; i < nr; i++) {
      mrts[i].format = g->color[i].view ? g->color[i].format : PIPE_FORMAT_NONE;
      mrts[i].decode_srgb = true;
   }
   if (g->has_depth || g->has_stencil)
      nr = MAX2(nr, 1);
   if (binning)
      nr = 0;

   emit_program_impl(ring, vp, fp, nr, mrts, false, g->msaa,
                     !binning && pipeline->per_sample, binning);
   if (vp->pvtmem_size || (!binning && fp->pvtmem_size)) {
      struct fd4vk_device *device = cmd->device;
      simple_mtx_lock(&device->pvt_lock);
      struct fd4vk_pvt pvs = device->pvt[0], pfs = device->pvt[1];
      simple_mtx_unlock(&device->pvt_lock);
      if (vp->pvtmem_size) {
         OUT_PKT0(ring, REG_A4XX_SP_VS_PVT_MEM_PARAM, 2);
         OUT_RING(ring, pvs.param);
         OUT_RELOC(ring, pvs.bo, 0, 0, 0);
      }
      if (!binning && fp->pvtmem_size) {
         OUT_PKT0(ring, REG_A4XX_SP_FS_PVT_MEM_PARAM, 2);
         OUT_RING(ring, pfs.param);
         OUT_RELOC(ring, pfs.bo, 0, 0, 0);
      }
   }
   emit_vertex_bufs(cmd, ring, vp);

   if (!binning) {
      OUT_PKT0(ring, REG_A4XX_RB_RENDER_COMPONENTS, 1);
      uint32_t comps = 0;
      for (unsigned i = 0; i < g->color_count; i++)
         if (g->color[i].view)
            comps |= 0xf << (4 * i);
      OUT_RING(ring, comps);
   }

   /* Depth and stencil */
   bool z_test = g->has_depth && dyn->ds.depth.test_enable;
   bool z_write = z_test && dyn->ds.depth.write_enable;
   bool s_test = g->has_stencil && dyn->ds.stencil.test_enable;
   bool fragz = fp->no_earlyz || fp->has_kill || fp->writes_pos || fp->writes_smask;
   bool latez = !fp->fs.early_fragment_tests && fragz;
   bool clamp = dyn->rs.depth_clamp_enable;

   OUT_PKT0(ring, REG_A4XX_RB_ALPHA_CONTROL, 1);
   OUT_RING(ring, A4XX_RB_ALPHA_CONTROL_ALPHA_TEST_FUNC(FUNC_ALWAYS));

   uint32_t stencil_control = 0, stencil_control2 = 0;
   uint32_t refmask = 0, refmask_bf = 0;
   if (s_test) {
      const struct vk_stencil_test_face_state *f = &dyn->ds.stencil.front;
      const struct vk_stencil_test_face_state *b = &dyn->ds.stencil.back;
      stencil_control =
         A4XX_RB_STENCIL_CONTROL_STENCIL_READ |
         A4XX_RB_STENCIL_CONTROL_STENCIL_ENABLE |
         A4XX_RB_STENCIL_CONTROL_FUNC(f->op.compare) |
         A4XX_RB_STENCIL_CONTROL_FAIL(f->op.fail) |
         A4XX_RB_STENCIL_CONTROL_ZPASS(f->op.pass) |
         A4XX_RB_STENCIL_CONTROL_ZFAIL(f->op.depth_fail) |
         A4XX_RB_STENCIL_CONTROL_STENCIL_ENABLE_BF |
         A4XX_RB_STENCIL_CONTROL_FUNC_BF(b->op.compare) |
         A4XX_RB_STENCIL_CONTROL_FAIL_BF(b->op.fail) |
         A4XX_RB_STENCIL_CONTROL_ZPASS_BF(b->op.pass) |
         A4XX_RB_STENCIL_CONTROL_ZFAIL_BF(b->op.depth_fail);
      stencil_control2 = A4XX_RB_STENCIL_CONTROL2_STENCIL_BUFFER;
      refmask = 0xff000000 |
                A4XX_RB_STENCILREFMASK_STENCILWRITEMASK(f->write_mask) |
                A4XX_RB_STENCILREFMASK_STENCILMASK(f->compare_mask) |
                A4XX_RB_STENCILREFMASK_STENCILREF(f->reference);
      refmask_bf = 0xff000000 |
                   A4XX_RB_STENCILREFMASK_BF_STENCILWRITEMASK(b->write_mask) |
                   A4XX_RB_STENCILREFMASK_BF_STENCILMASK(b->compare_mask) |
                   A4XX_RB_STENCILREFMASK_BF_STENCILREF(b->reference);
   }
   OUT_PKT0(ring, REG_A4XX_RB_STENCIL_CONTROL, 2);
   OUT_RING(ring, stencil_control);
   OUT_RING(ring, stencil_control2);
   OUT_PKT0(ring, REG_A4XX_RB_STENCILREFMASK, 2);
   OUT_RING(ring, refmask);
   OUT_RING(ring, refmask_bf);

   OUT_PKT0(ring, REG_A4XX_RB_DEPTH_CONTROL, 1);
   OUT_RING(ring, A4XX_RB_DEPTH_CONTROL_ZFUNC(z_test ? dyn->ds.depth.compare_op
                                                     : FUNC_ALWAYS) |
                     COND(z_test, A4XX_RB_DEPTH_CONTROL_Z_TEST_ENABLE |
                                     A4XX_RB_DEPTH_CONTROL_Z_READ_ENABLE) |
                     COND(z_write, A4XX_RB_DEPTH_CONTROL_Z_WRITE_ENABLE) |
                     COND(clamp, A4XX_RB_DEPTH_CONTROL_Z_CLAMP_ENABLE) |
                     COND(latez, A4XX_RB_DEPTH_CONTROL_EARLY_Z_DISABLE) |
                     COND(fragz && fp->fragcoord_compmask != 0,
                          A4XX_RB_DEPTH_CONTROL_FORCE_FRAGZ_TO_FS));
   OUT_PKT0(ring, REG_A4XX_GRAS_ALPHA_CONTROL, 1);
   OUT_RING(ring, COND(latez, A4XX_GRAS_ALPHA_CONTROL_ALPHA_TEST_ENABLE) |
                     COND(fragz && fp->fragcoord_compmask != 0,
                          A4XX_GRAS_ALPHA_CONTROL_FORCE_FRAGZ_TO_FS));

   /* Rasterizer */
   uint32_t su = A4XX_GRAS_SU_MODE_CONTROL_LINEHALFWIDTH(dyn->rs.line.width / 2.0f) |
                 A4XX_GRAS_SU_MODE_CONTROL_RENDERING_PASS |
                 COND(cmd->gfx_state.msaa, A4XX_GRAS_SU_MODE_CONTROL_MSAA_ENABLE);
   if (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT)
      su |= A4XX_GRAS_SU_MODE_CONTROL_CULL_FRONT;
   if (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT)
      su |= A4XX_GRAS_SU_MODE_CONTROL_CULL_BACK;
   if (dyn->rs.front_face == VK_FRONT_FACE_CLOCKWISE)
      su |= A4XX_GRAS_SU_MODE_CONTROL_FRONT_CW;
   if (dyn->rs.depth_bias.enable)
      su |= A4XX_GRAS_SU_MODE_CONTROL_POLY_OFFSET;
   OUT_PKT0(ring, REG_A4XX_GRAS_SU_MODE_CONTROL, 1);
   OUT_RING(ring, su);

   OUT_PKT0(ring, REG_A4XX_GRAS_SU_POINT_MINMAX, 2);
   OUT_RING(ring, A4XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                     A4XX_GRAS_SU_POINT_MINMAX_MAX(4092.0f));
   OUT_RING(ring, A4XX_GRAS_SU_POINT_SIZE(1.0f));

   OUT_PKT0(ring, REG_A4XX_GRAS_SU_POLY_OFFSET_SCALE, 3);
   OUT_RING(ring, A4XX_GRAS_SU_POLY_OFFSET_SCALE(dyn->rs.depth_bias.slope_factor));
   /* The offset wraps around past 2^bits units of a unorm depth buffer
    * instead of saturating: limit it to half the depth range, still enough
    * to push any depth past 0 or 1 for the clamp */
   uint32_t zbits = depth_bits(g->has_depth ? g->zs.format : PIPE_FORMAT_NONE);
   uint32_t bias_bits = MIN2(zbits, 24);
   float bias_max = zbits == 32 ? 1e30f : (float)(1u << (bias_bits - 1));
   OUT_RING(ring, A4XX_GRAS_SU_POLY_OFFSET_OFFSET(
                     CLAMP(dyn->rs.depth_bias.constant_factor * 2.0f *
                              /* D16 kept as Z24X8: in units of 2^-16 */
                              (g->has_depth && g->zs.view &&
                               g->zs.view->image->vk.format == VK_FORMAT_D16_UNORM &&
                               g->zs.format == PIPE_FORMAT_Z24X8_UNORM ? 256.0f : 1.0f),
                           -bias_max, bias_max)));
   OUT_RING(ring, A4XX_GRAS_SU_POLY_OFFSET_CLAMP(dyn->rs.depth_bias.clamp));

   bool depth_clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);
   OUT_PKT0(ring, REG_A4XX_GRAS_CL_CLIP_CNTL, 1);
   OUT_RING(ring, 0x80000 |
                     COND(!depth_clip, A4XX_GRAS_CL_CLIP_CNTL_ZNEAR_CLIP_DISABLE |
                                          A4XX_GRAS_CL_CLIP_CNTL_ZFAR_CLIP_DISABLE) |
                     COND(!dyn->vp.depth_clip_negative_one_to_one,
                          A4XX_GRAS_CL_CLIP_CNTL_ZERO_GB_SCALE_Z));

   uint32_t vtx_cntl =
      COND(dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT,
           A4XX_PC_PRIM_VTX_CNTL_PROVOKING_VTX_LAST) |
      COND(indexed && dyn->ia.primitive_restart_enable,
           A4XX_PC_PRIM_VTX_CNTL_PRIMITIVE_RESTART) |
      COND(vp->writes_psize, A4XX_PC_PRIM_VTX_CNTL_PSIZE);
   if (fp->total_in > 0) {
      uint32_t varout = align(fp->total_in, 16) / 16;
      if (varout > 1)
         varout = align(varout, 2);
      vtx_cntl |= A4XX_PC_PRIM_VTX_CNTL_VAROUT(varout);
   }
   uint32_t vtx_cntl2 =
      A4XX_PC_PRIM_VTX_CNTL2_POLYMODE_FRONT_PTYPE(poly_mode(dyn->rs.polygon_mode)) |
      A4XX_PC_PRIM_VTX_CNTL2_POLYMODE_BACK_PTYPE(poly_mode(dyn->rs.polygon_mode)) |
      COND(dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL,
           A4XX_PC_PRIM_VTX_CNTL2_POLYMODE_ENABLE);
   OUT_PKT0(ring, REG_A4XX_PC_PRIM_VTX_CNTL, 2);
   OUT_RING(ring, vtx_cntl);
   OUT_RING(ring, vtx_cntl2);

   /* Scissor, inside the render area */
   const VkRect2D *sc = &dyn->vp.scissors[0];
   int32_t minx = MAX2(sc->offset.x, g->area.offset.x);
   int32_t miny = MAX2(sc->offset.y, g->area.offset.y);
   int32_t maxx = MIN2((int64_t)sc->offset.x + sc->extent.width,
                       (int64_t)g->area.offset.x + g->area.extent.width);
   int32_t maxy = MIN2((int64_t)sc->offset.y + sc->extent.height,
                       (int64_t)g->area.offset.y + g->area.extent.height);
   if (dyn->vp.scissor_count == 0) {
      minx = g->area.offset.x;
      miny = g->area.offset.y;
      maxx = minx + g->area.extent.width;
      maxy = miny + g->area.extent.height;
   }
   /* Rasterizer discard: the vertex shader runs, nothing is rasterized */
   if (maxx <= minx || maxy <= miny || dyn->rs.rasterizer_discard_enable) {
      minx = miny = 1;
      maxx = maxy = 1; /* BR is inclusive: empty */
   }
   OUT_PKT0(ring, REG_A4XX_GRAS_SC_WINDOW_SCISSOR_BR, 2);
   OUT_RING(ring, A4XX_GRAS_SC_WINDOW_SCISSOR_BR_X(maxx - 1) |
                     A4XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(maxy - 1));
   OUT_RING(ring, A4XX_GRAS_SC_WINDOW_SCISSOR_TL_X(minx) |
                     A4XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(miny));

   /* Viewport */
   const VkViewport *vpt = &dyn->vp.viewports[0];
   bool halfz = !dyn->vp.depth_clip_negative_one_to_one;
   float zscale = halfz ? vpt->maxDepth - vpt->minDepth
                        : (vpt->maxDepth - vpt->minDepth) / 2.0f;
   float zoff = halfz ? vpt->minDepth : (vpt->maxDepth + vpt->minDepth) / 2.0f;
   OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_GRAS_CL_VPORT_XOFFSET_0, 6);
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_XOFFSET_0(vpt->x + vpt->width / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_XSCALE_0(vpt->width / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_YOFFSET_0(vpt->y + vpt->height / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_YSCALE_0(vpt->height / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_ZOFFSET_0(zoff));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_ZSCALE_0(zscale));

   float zmin = MIN2(vpt->minDepth, vpt->maxDepth);
   float zmax = MAX2(vpt->minDepth, vpt->maxDepth);
   uint32_t bits = depth_bits(g->has_depth ? g->zs.format : PIPE_FORMAT_NONE);
   OUT_PKT0(ring, REG_A4XX_RB_VPORT_Z_CLAMP(0), 2);
   if (bits == 32) {
      OUT_RING(ring, fui(zmin));
      OUT_RING(ring, fui(zmax));
   } else if (bits == 16) {
      OUT_RING(ring, (uint32_t)(zmin * 0xffff));
      OUT_RING(ring, (uint32_t)(zmax * 0xffff));
   } else {
      OUT_RING(ring, (uint32_t)(zmin * 0xffffff));
      OUT_RING(ring, (uint32_t)(zmax * 0xffffff));
   }

   /* Blend */
   if (!binning) {
      uint32_t mrt_blend = 0;
      for (unsigned i = 0; i < FD4VK_MAX_RTS; i++) {
         const struct vk_color_blend_attachment_state *att = &dyn->cb.attachments[i];
         enum pipe_format format = i < g->color_count && g->color[i].view
                                      ? g->color[i].format : PIPE_FORMAT_NONE;
         bool is_int = format && util_format_is_pure_integer(format);
         bool has_alpha = format && util_format_has_alpha(format);
         bool enabled = i < dyn->cb.attachment_count &&
                        (dyn->cb.color_write_enables & BITFIELD_BIT(i));
         uint32_t mask = enabled ? att->write_mask : 0;
         bool logic = dyn->cb.logic_op_enable && !util_format_is_float(format);
         uint32_t control =
            A4XX_RB_MRT_CONTROL_ROP_CODE(logic ? rop_code(dyn->cb.logic_op) : ROP_COPY) |
            COND(logic, A4XX_RB_MRT_CONTROL_ROP_ENABLE) |
            A4XX_RB_MRT_CONTROL_COMPONENT_ENABLE(mask);

         if (enabled && att->blend_enable && !is_int && !logic) {
            control |= A4XX_RB_MRT_CONTROL_READ_DEST_ENABLE |
                       A4XX_RB_MRT_CONTROL_BLEND | A4XX_RB_MRT_CONTROL_BLEND2;
            mrt_blend |= 1 << i;
         }
         if (logic) {
            control |= A4XX_RB_MRT_CONTROL_READ_DEST_ENABLE;
            mrt_blend |= 1 << i;
         }
         if (is_int && !logic) {
            control &= A4XX_RB_MRT_CONTROL_COMPONENT_ENABLE__MASK;
            control |= A4XX_RB_MRT_CONTROL_ROP_CODE(ROP_COPY);
         }
         if (!has_alpha)
            control &= ~A4XX_RB_MRT_CONTROL_BLEND2;

         OUT_PKT0(ring, REG_A4XX_RB_MRT_CONTROL(i), 1);
         OUT_RING(ring, control);
         OUT_PKT0(ring, REG_A4XX_RB_MRT_BLEND_CONTROL(i), 1);
         OUT_RING(ring,
                  A4XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR(blend_factor(att->src_color_blend_factor)) |
                     A4XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE(blend_op(att->color_blend_op)) |
                     A4XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR(blend_factor(att->dst_color_blend_factor)) |
                     A4XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR(blend_factor(att->src_alpha_blend_factor)) |
                     A4XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE(blend_op(att->alpha_blend_op)) |
                     A4XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR(blend_factor(att->dst_alpha_blend_factor)));
      }
      OUT_PKT0(ring, REG_A4XX_RB_FS_OUTPUT, 1);
      OUT_RING(ring, A4XX_RB_FS_OUTPUT_ENABLE_BLEND(mrt_blend) |
                        A4XX_RB_FS_OUTPUT_INDEPENDENT_BLEND |
                        A4XX_RB_FS_OUTPUT_SAMPLE_MASK(dyn->ms.sample_mask & 0xffff));

      const float *bc = dyn->cb.blend_constants;
      OUT_PKT0(ring, REG_A4XX_RB_BLEND_RED, 8);
      OUT_RING(ring, A4XX_RB_BLEND_RED_FLOAT(bc[0]) |
                        A4XX_RB_BLEND_RED_UINT(CLAMP(bc[0], 0.f, 1.f) * 0xff) |
                        A4XX_RB_BLEND_RED_SINT(CLAMP(bc[0], -1.f, 1.f) * 0x7f));
      OUT_RING(ring, A4XX_RB_BLEND_RED_F32(bc[0]));
      OUT_RING(ring, A4XX_RB_BLEND_GREEN_FLOAT(bc[1]) |
                        A4XX_RB_BLEND_GREEN_UINT(CLAMP(bc[1], 0.f, 1.f) * 0xff) |
                        A4XX_RB_BLEND_GREEN_SINT(CLAMP(bc[1], -1.f, 1.f) * 0x7f));
      OUT_RING(ring, A4XX_RB_BLEND_GREEN_F32(bc[1]));
      OUT_RING(ring, A4XX_RB_BLEND_BLUE_FLOAT(bc[2]) |
                        A4XX_RB_BLEND_BLUE_UINT(CLAMP(bc[2], 0.f, 1.f) * 0xff) |
                        A4XX_RB_BLEND_BLUE_SINT(CLAMP(bc[2], -1.f, 1.f) * 0x7f));
      OUT_RING(ring, A4XX_RB_BLEND_BLUE_F32(bc[2]));
      OUT_RING(ring, A4XX_RB_BLEND_ALPHA_FLOAT(bc[3]) |
                        A4XX_RB_BLEND_ALPHA_UINT(CLAMP(bc[3], 0.f, 1.f) * 0xff) |
                        A4XX_RB_BLEND_ALPHA_SINT(CLAMP(bc[3], -1.f, 1.f) * 0x7f));
      OUT_RING(ring, A4XX_RB_BLEND_ALPHA_F32(bc[3]));
   }

   /* Resources and constants */
   struct fd4vk_bound bound;
   struct fd4vk_descriptor ssbos[FD4VK_MAX_SSBOS];
   uint32_t ssbo_count = MIN2(pipeline->ssbo_count, FD4VK_MAX_SSBOS);
   gather_textures(&cmd->gfx, pipeline, &bound);
   gather_buffers(&cmd->gfx, pipeline, false, ssbos, ssbo_count);

   emit_textures(cmd, ring, SB4_VS_TEX, REG_A4XX_TPL1_TP_VS_BORDER_COLOR_BASE_ADDR,
                 vp, pipeline, &bound);
   if (!binning) {
      emit_textures(cmd, ring, SB4_FS_TEX, REG_A4XX_TPL1_TP_FS_BORDER_COLOR_BASE_ADDR,
                    fp, pipeline, &bound);
      emit_ssbos(ring, SB4_SSBO, ssbo_count, ssbos);
      emit_images(ring, SB4_FS_TEX, SB4_SSBO, fp, pipeline, &bound);
   } else if (vp->has_ssbo) {
      /* SSBOs the binning VS reads */
      emit_ssbos(ring, SB4_SSBO, ssbo_count, ssbos);
   }

   /* The binning variant shares the const layout; the constant data is the
    * non-binning variant's */
   emit_consts(cmd, ring, SB4_VS_SHADER, &cmd->gfx, pipeline,
               binning ? vp->nonbinning : vp, cmd->push);
   emit_immediates(ring, SB4_VS_SHADER, vp);
   emit_vs_driver_params(ring, vp, vtxid_base, instid_base, indexed);
   if (!binning) {
      emit_consts(cmd, ring, SB4_FS_SHADER, &cmd->gfx, pipeline, fp, cmd->push);
      emit_immediates(ring, SB4_FS_SHADER, fp);
   }
   /* Multiview: gl_ViewIndex (c0.x) of the view being replayed, from the
    * memory the tile code writes, with every draw */
   if (g->view_bo) {
      for (unsigned sb = 0; sb < 2; sb++) {
         OUT_PKT3(ring, CP_LOAD_STATE4, 2);
         OUT_RING(ring, CP_LOAD_STATE4_0_DST_OFF(0) |
                           CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                           CP_LOAD_STATE4_0_STATE_BLOCK(sb ? SB4_FS_SHADER
                                                           : SB4_VS_SHADER) |
                           CP_LOAD_STATE4_0_NUM_UNIT(1));
         OUT_RELOC(ring, g->view_bo, g->view_off,
                   CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS), 0);
      }
   }

   OUT_PKT0(ring, REG_A4XX_VFD_INDEX_OFFSET, 2);
   OUT_RING(ring, vtxid_base);
   OUT_RING(ring, instid_base);
   OUT_PKT0(ring, REG_A4XX_PC_RESTART_INDEX, 1);
   OUT_RING(ring, indexed && dyn->ia.primitive_restart_enable
                     ? (g->ib.index_size == 1 ? 0xff
                        : g->ib.index_size == 2 ? 0xffff : 0xffffffff)
                     : 0xffffffff);
}

static uint32_t
draw_initiator(enum pc_di_primtype prim, enum pc_di_src_sel src,
               uint32_t index_size)
{
   enum a4xx_index_size isz = index_size == 1 ? INDEX4_SIZE_8_BIT
                              : index_size == 2 ? INDEX4_SIZE_16_BIT
                                                : INDEX4_SIZE_32_BIT;
   return CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
          CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(src) |
          CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(isz) |
          CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY);
}

/* Points take their size from the VS only with the _PSIZE primitive, as
 * fd4_draw_emit() */
static enum pc_di_primtype
draw_prim(struct fd4vk_cmd_buffer *cmd, const struct ir3_shader_variant *vp)
{
   enum pc_di_primtype prim =
      prim_type(cmd->vk.dynamic_graphics_state.ia.primitive_topology);
   if (prim == DI_PT_POINTLIST && vp->writes_psize)
      prim = DI_PT_POINTLIST_PSIZE;
   return prim;
}

/* Variants for the bound textures of a graphics pipeline */
static bool
gfx_variants(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline *pipeline,
             const struct ir3_shader_variant **vp,
             const struct ir3_shader_variant **fp)
{
   *vp = pipeline->vs;
   *fp = pipeline->fs;
   if (!pipeline->uses_tg4 && !pipeline->tex_count)
      return true;

   struct fd4vk_bound bound;
   gather_textures(&cmd->gfx, pipeline, &bound);
   uint16_t astc = astc_srgb_mask(pipeline, &bound);
   if (!pipeline->uses_tg4 && !astc)
      return true;

   struct ir3_shader_key key = {
      .has_per_samp = true, .vastc_srgb = astc, .fastc_srgb = astc,
      .safe_constlen = pipeline->safe_constlen,
   };
   for (uint32_t i = 0; pipeline->uses_tg4 && i < MIN2(pipeline->tex_count, 16); i++) {
      const struct fd4vk_descriptor *d = &bound.tex[i];
      uint16_t swz = d->iview ? d->iview->swizzle_key
                     : d->bview ? d->bview->swizzle_key : 0x688;
      key.vsampler_swizzles[i] = swz;
      key.fsampler_swizzles[i] = swz;
   }
   *vp = gfx_variant(cmd->device, pipeline->vs_shader, &key);
   *fp = gfx_variant(cmd->device, pipeline->fs_shader, &key);
   if (*vp && *fp && !key.safe_constlen && !gfx_constlen_fits(*vp, *fp)) {
      key.safe_constlen = true;
      *vp = gfx_variant(cmd->device, pipeline->vs_shader, &key);
      *fp = gfx_variant(cmd->device, pipeline->fs_shader, &key);
   }
   return *vp && *fp;
}

static uint32_t
draw_dwords(struct fd4vk_pipeline *pipeline, const struct ir3_shader_variant *vp,
            const struct ir3_shader_variant *fp, uint32_t extra)
{
   return 2400 + 48 * IR3_MAX_UBO_PUSH_RANGES + 1400 +
          4 * (vp->imm_state.count + fp->imm_state.count) + 16 * 16 +
          32 * pipeline->img_count + extra;
}

static void bin_fail(struct fd4vk_gfx_state *g, enum fd4vk_bin_reason reason);

static struct fd_ringbuffer *
draw_begin(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline **pipeline,
           const struct ir3_shader_variant **vp,
           const struct ir3_shader_variant **fp, uint32_t extra)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   *pipeline = cmd->gfx.pipeline;
   if (!*pipeline || !g->rendering)
      return NULL;
   /* A pass without attachments renders with the pipeline's sample count */
   if (!g->msaa && (*pipeline)->raster_samples > 1 && !g->zs.view) {
      bool any = false;
      for (unsigned i = 0; i < g->color_count; i++)
         any |= g->color[i].view != NULL;
      if (!any) {
         g->msaa = msaa_value((*pipeline)->raster_samples);
         bin_fail(g, FD4VK_BIN_MSAA);
      }
   }
   if (!gfx_variants(cmd, *pipeline, vp, fp)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return NULL;
   }
   return fd4vk_cs_reserve(cmd, draw_dwords(*pipeline, *vp, *fp, extra));
}

/* Hardware binning: the pass's draws are recorded a second time into a
 * binning command stream, run once in RB_TILING_PASS mode to write the
 * visibility streams of the VSC pipes; the pass's own draws then use the
 * visibility of the tile they are replayed for (fd4_gmem.c) */

#define FD4VK_BIN_MAX_DRAWS 4096

static void
bin_fail(struct fd4vk_gfx_state *g, enum fd4vk_bin_reason reason)
{
   if (g->bin_ok) {
      g->bin_ok = false;
      g->bin_reason = reason;
   }
}

/* Room in the binning command stream of the pass */
static struct fd_ringbuffer *
bin_reserve(struct fd4vk_cmd_buffer *cmd, uint32_t dwords)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   struct fd_ringbuffer *pass_ring = cmd->ring;

   cmd->ring = g->bin_ring;
   cmd->cur_chunks = &g->bin_chunks;
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, dwords);
   g->bin_ring = cmd->ring;
   cmd->ring = pass_ring;
   cmd->cur_chunks = &g->pass_chunks;
   return ring;
}

/* The binning variant of a draw's VS, or NULL when the pass can't be
 * binned */
static const struct ir3_shader_variant *
bin_variant(struct fd4vk_cmd_buffer *cmd, struct fd4vk_pipeline *pipeline,
            const struct ir3_shader_variant *vp)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   if (!g->bin_ok)
      return NULL;
   if (pipeline->vs_writes_memory)
      bin_fail(g, FD4VK_BIN_VS_WRITES);
   else if (!vp->binning || !vp->binning->bo)
      bin_fail(g, FD4VK_BIN_NO_VARIANT);
   else if (g->bin_draws >= FD4VK_BIN_MAX_DRAWS)
      bin_fail(g, FD4VK_BIN_TOO_MANY_DRAWS);
   return g->bin_ok ? vp->binning : NULL;
}

/* A draw initiator of the pass that becomes USE_VISIBILITY when binned */
static void
out_draw_initiator(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
                   uint32_t initiator)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   if (g->bin_ok) {
      struct fd4vk_bin_patch *patch =
         util_dynarray_grow_bytes(&g->bin_patches, 1, sizeof(*patch));
      if (patch)
         *patch = (struct fd4vk_bin_patch) { ring->cur, initiator };
      else
         bin_fail(g, FD4VK_BIN_OOM);
   }
   OUT_RING(ring, initiator);
}

/* CmdDraw and CmdDrawIndexed */
static void
draw_direct(struct fd4vk_cmd_buffer *cmd, bool indexed, uint32_t count,
            uint32_t instances, uint32_t first, int32_t vtx_base,
            uint32_t inst_base)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   const struct ir3_shader_variant *vp, *fp;
   struct fd4vk_pipeline *pipeline;

   struct fd_ringbuffer *ring = draw_begin(cmd, &pipeline, &vp, &fp, 8);
   if (!ring)
      return;
   const struct ir3_shader_variant *bs = bin_variant(cmd, pipeline, vp);

   for (unsigned pass = 0; pass < (bs ? 2 : 1); pass++) {
      bool binning = pass == 1;
      const struct ir3_shader_variant *v = binning ? bs : vp;
      if (binning) {
         ring = bin_reserve(cmd, draw_dwords(pipeline, bs, &binning_fs, 8));
         if (!ring) {
            bin_fail(g, FD4VK_BIN_OOM);
            return;
         }
      }

      emit_draw_state(cmd, ring, pipeline, v, binning ? &binning_fs : fp,
                      indexed, vtx_base, inst_base, binning);
      uint32_t initiator =
         indexed ? draw_initiator(draw_prim(cmd, v), DI_SRC_SEL_DMA, g->ib.index_size)
                 : draw_initiator(draw_prim(cmd, v), DI_SRC_SEL_AUTO_INDEX, 4);
      OUT_PKT3(ring, CP_DRAW_INDX_OFFSET, indexed ? 6 : 3);
      if (binning)
         OUT_RING(ring, initiator);
      else
         out_draw_initiator(cmd, ring, initiator);
      OUT_RING(ring, instances);
      OUT_RING(ring, count);
      if (indexed) {
         OUT_RING(ring, 0x0);
         OUT_RELOC(ring, g->ib.bo,
                   g->ib.offset + (uint64_t)first * g->ib.index_size, 0, 0);
         OUT_RING(ring, count * g->ib.index_size);
      }
   }
   if (bs)
      g->bin_draws++;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
              uint32_t instanceCount, uint32_t firstVertex,
              uint32_t firstInstance)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);

   if (!vertexCount || !instanceCount)
      return;
   draw_direct(cmd, false, vertexCount, instanceCount, 0, firstVertex,
               firstInstance);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                     uint32_t instanceCount, uint32_t firstIndex,
                     int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);

   if (!indexCount || !instanceCount || !cmd->gfx_state.ib.bo)
      return;
   draw_direct(cmd, true, indexCount, instanceCount, firstIndex, vertexOffset,
               firstInstance);
}

static void
draw_indirect(struct fd4vk_cmd_buffer *cmd, struct fd4vk_buffer *buffer,
              VkDeviceSize offset, uint32_t drawCount, uint32_t stride,
              bool indexed)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   const struct ir3_shader_variant *vp, *fp;
   struct fd4vk_pipeline *pipeline;

   if (indexed && !g->ib.bo)
      return;

   for (uint32_t i = 0; i < drawCount; i++) {
      struct fd_ringbuffer *ring = draw_begin(cmd, &pipeline, &vp, &fp, 64);
      if (!ring)
         return;
      uint64_t off = buffer->offset + offset + (uint64_t)i * stride;
      enum pc_di_primtype prim =
         draw_prim(cmd, vp);

      /* Not binned */
      bin_fail(g, FD4VK_BIN_INDIRECT);
      emit_draw_state(cmd, ring, pipeline, vp, fp, indexed, 0, 0, false);
      emit_vs_driver_params_indirect(cmd, ring, vp, buffer->mem->bo, off,
                                     indexed, i);

      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
      if (indexed) {
         OUT_PKT3(ring, CP_DRAW_INDX_INDIRECT, 4);
         OUT_RING(ring, draw_initiator(prim, DI_SRC_SEL_DMA, g->ib.index_size));
         OUT_RELOC(ring, g->ib.bo, g->ib.offset, 0, 0);
         OUT_RING(ring, A4XX_CP_DRAW_INDX_INDIRECT_2_INDX_SIZE(g->ib.size));
         OUT_RELOC(ring, buffer->mem->bo, off, 0, 0);
      } else {
         OUT_PKT3(ring, CP_DRAW_INDIRECT, 2);
         OUT_RING(ring, draw_initiator(prim, DI_SRC_SEL_AUTO_INDEX, 4));
         OUT_RELOC(ring, buffer->mem->bo, off, 0, 0);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                      VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, _buffer);
   draw_indirect(cmd, buffer, offset, drawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                             VkDeviceSize offset, uint32_t drawCount,
                             uint32_t stride)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_buffer, buffer, _buffer);
   draw_indirect(cmd, buffer, offset, drawCount, stride, true);
}

/* Internal graphics pipelines */

static VkResult
gfx_meta_pipeline(struct fd4vk_device *device, const uint32_t *fs_code,
                  size_t fs_size, VkPipeline *out)
{
   VkDevice _device = fd4vk_device_to_handle(device);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, device->gfx_meta_layout);
   const VkShaderModuleCreateInfo vs_smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(fd4vk_rect_spv),
      .pCode = fd4vk_rect_spv,
   };
   const VkShaderModuleCreateInfo fs_smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = fs_size,
      .pCode = fs_code,
   };
   const VkPipelineShaderStageCreateInfo vs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &vs_smci,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .pName = "main",
   };
   const VkPipelineShaderStageCreateInfo fs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &fs_smci,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };
   struct fd4vk_pipeline *pipeline =
      vk_object_zalloc(&device->vk, NULL, sizeof(*pipeline),
                       VK_OBJECT_TYPE_PIPELINE);
   if (!pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = gfx_pipeline_compile(device, pipeline, layout, &vs, &fs, NULL);
   *out = fd4vk_pipeline_to_handle(pipeline);
   if (result != VK_SUCCESS) {
      fd4vk_DestroyPipeline(_device, *out, NULL);
      *out = VK_NULL_HANDLE;
   }
   return result;
}

static bool
gfx_meta_get(struct fd4vk_cmd_buffer *cmd)
{
   struct fd4vk_device *device = cmd->device;
   VkDevice _device = fd4vk_device_to_handle(device);
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&device->meta_lock);
   if (!device->gfx_meta_set_layout) {
      const VkDescriptorSetLayoutBinding binding = {
         0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
         VK_SHADER_STAGE_FRAGMENT_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      result = fd4vk_CreateDescriptorSetLayout(_device, &dslci, NULL,
                                               &device->gfx_meta_set_layout);
   }
   if (result == VK_SUCCESS && !device->gfx_meta_layout) {
      const VkPushConstantRange range = {
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 160,
      };
      const VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &device->gfx_meta_set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &range,
      };
      result = device->vk.dispatch_table.CreatePipelineLayout(
         _device, &plci, NULL, &device->gfx_meta_layout);
   }
   if (result == VK_SUCCESS && !device->blit3d_pipeline)
      result = gfx_meta_pipeline(device, fd4vk_blit3d_f_spv, sizeof(fd4vk_blit3d_f_spv),
                                 &device->blit3d_pipeline);
   if (result == VK_SUCCESS && !device->clear_pipeline)
      result = gfx_meta_pipeline(device, fd4vk_clear_spv, sizeof(fd4vk_clear_spv),
                                 &device->clear_pipeline);
   static const struct { const uint32_t *code; size_t size; } restore[3] = {
      { fd4vk_restore_f_spv, sizeof(fd4vk_restore_f_spv) },
      { fd4vk_restore_u_spv, sizeof(fd4vk_restore_u_spv) },
      { fd4vk_restore_i_spv, sizeof(fd4vk_restore_i_spv) },
   };
   static const struct { const uint32_t *code; size_t size; } blit[3] = {
      { fd4vk_blit_f_spv, sizeof(fd4vk_blit_f_spv) },
      { fd4vk_blit_u_spv, sizeof(fd4vk_blit_u_spv) },
      { fd4vk_blit_i_spv, sizeof(fd4vk_blit_i_spv) },
   };
   static const struct { const uint32_t *code; size_t size; } resolve[3] = {
      { fd4vk_resolve_f_spv, sizeof(fd4vk_resolve_f_spv) },
      { fd4vk_resolve_u_spv, sizeof(fd4vk_resolve_u_spv) },
      { fd4vk_resolve_i_spv, sizeof(fd4vk_resolve_i_spv) },
   };
   for (unsigned i = 0; i < 3 && result == VK_SUCCESS; i++) {
      if (!device->resolve_pipeline[i])
         result = gfx_meta_pipeline(device, resolve[i].code, resolve[i].size,
                                    &device->resolve_pipeline[i]);
   }
   for (unsigned i = 0; i < 3 && result == VK_SUCCESS; i++) {
      if (!device->restore_pipeline[i])
         result = gfx_meta_pipeline(device, restore[i].code, restore[i].size,
                                    &device->restore_pipeline[i]);
      if (result == VK_SUCCESS && !device->blit_pipeline[i])
         result = gfx_meta_pipeline(device, blit[i].code, blit[i].size,
                                    &device->blit_pipeline[i]);
   }
   simple_mtx_unlock(&device->meta_lock);

   if (result != VK_SUCCESS)
      vk_command_buffer_set_error(&cmd->vk, result);
   return result == VK_SUCCESS;
}

void
fd4vk_gfx_meta_finish(struct fd4vk_device *device)
{
   VkDevice _device = fd4vk_device_to_handle(device);

   fd4vk_DestroyPipeline(_device, device->clear_pipeline, NULL);
   fd4vk_DestroyPipeline(_device, device->blit3d_pipeline, NULL);
   for (unsigned i = 0; i < 3; i++) {
      fd4vk_DestroyPipeline(_device, device->restore_pipeline[i], NULL);
      fd4vk_DestroyPipeline(_device, device->blit_pipeline[i], NULL);
      fd4vk_DestroyPipeline(_device, device->resolve_pipeline[i], NULL);
   }
   if (device->gfx_meta_layout)
      device->vk.dispatch_table.DestroyPipelineLayout(
         _device, device->gfx_meta_layout, NULL);
   if (device->gfx_meta_set_layout)
      vk_descriptor_set_layout_unref(
         &device->vk,
         vk_descriptor_set_layout_from_handle(device->gfx_meta_set_layout));
}

/* Occlusion queries */

/* Sample the counters to the tile's sample area + k * 128, as
 * occlusion_get_sample() in fd4_query.c */
static void
emit_occlusion_sample(struct fd4vk_cmd_buffer *cmd, uint32_t k)
{
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 16);
   if (!ring)
      return;

   bin_fail(&cmd->gfx_state, FD4VK_BIN_QUERY);

   OUT_PKT3(ring, CP_SET_CONSTANT, 3);
   OUT_RING(ring, ((0x4 << 16) | (REG_A4XX_RB_SAMPLE_COUNT_CONTROL - 0x2000)) |
                     0x80000000);
   OUT_RING(ring, REG_AXXX_CP_SCRATCH_REG4);
   OUT_RING(ring, A4XX_RB_SAMPLE_COUNT_CONTROL_COPY | (k * 128));

   OUT_PKT3(ring, CP_DRAW_INDX_OFFSET, 3);
   OUT_RING(ring, draw_initiator(DI_PT_POINTLIST_PSIZE, DI_SRC_SEL_AUTO_INDEX, 4));
   OUT_RING(ring, 1);
   OUT_RING(ring, 0);

   OUT_PKT3(ring, CP_EVENT_WRITE, 1);
   OUT_RING(ring, ZPASS_DONE);
}

static void
occlusion_pass_start(struct fd4vk_cmd_buffer *cmd, struct fd_bo *bo,
                     uint32_t offset)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   if (g->occ_count == ARRAY_SIZE(g->occ))
      return;
   g->occ[g->occ_count++] = (typeof(g->occ[0])) {
      .bo = bo, .offset = offset, .start = g->sample_count, .end = -1,
   };
   emit_occlusion_sample(cmd, g->sample_count++);
}

static void
occlusion_pass_end(struct fd4vk_cmd_buffer *cmd, bool final)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   for (unsigned i = 0; i < g->occ_count; i++) {
      if (g->occ[i].end < 0) {
         g->occ[i].end = g->sample_count;
         g->occ[i].final = final;
         emit_occlusion_sample(cmd, g->sample_count++);
      }
   }
}

void
fd4vk_cmd_occlusion_begin(struct fd4vk_cmd_buffer *cmd, struct fd_bo *bo,
                          uint32_t offset)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   g->active_occ.bo = bo;
   g->active_occ.offset = offset;
   g->active_occ.active = true;
   if (g->rendering)
      occlusion_pass_start(cmd, bo, offset);
}

void
fd4vk_cmd_occlusion_end(struct fd4vk_cmd_buffer *cmd, struct fd_bo *bo,
                        uint32_t offset)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   g->active_occ.active = false;
   if (g->rendering) {
      /* Available once the pass's results are added up */
      occlusion_pass_end(cmd, true);
   } else {
      struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 12);
      if (!ring)
         return;
      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
      OUT_PKT3(ring, CP_MEM_WRITE, 3);
      OUT_RELOC(ring, bo, offset + 8, 0, 0);
      OUT_RING(ring, 1);
      OUT_RING(ring, 0);
   }
}

/* Render passes */

/* End the pass with its attachments stored and go on in a new one that
 * loads them: input attachments, read from memory, then see what the pass
 * rendered before (self-dependencies of a subpass). Resolves wait for the
 * second part. */
void
fd4vk_cmd_split_pass(struct fd4vk_cmd_buffer *cmd)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   if (!g->rendering)
      return;

   VkRenderingInfo info = g->info;
   for (unsigned i = 0; i < g->color_count; i++) {
      g->color[i].store = VK_ATTACHMENT_STORE_OP_STORE;
      g->color[i].resolve = NULL;
   }
   if (g->zs.view) {
      g->zs.store = g->stencil_store = VK_ATTACHMENT_STORE_OP_STORE;
      g->zs.resolve = NULL;
   }
   fd4vk_CmdEndRendering(fd4vk_cmd_buffer_to_handle(cmd));

   info.flags |= VK_RENDERING_RESUMING_BIT;
   fd4vk_CmdBeginRendering(fd4vk_cmd_buffer_to_handle(cmd), &info);
}

struct fd4vk_gmem {
   uint32_t bin_w, bin_h, nbins_x, nbins_y;
   uint32_t minx, miny, width, height;
};

static bool
layout_gmem(struct fd4vk_cmd_buffer *cmd, struct fd4vk_gmem *gmem,
            uint32_t nbins_x, uint32_t nbins_y)
{
   const struct fd_dev_info *info = fd_dev_info_raw(&cmd->device->pdev->dev_id);
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   const uint32_t gmem_align = 0x4000;
   uint32_t total = 0;

   uint32_t bin_w = align(DIV_ROUND_UP(gmem->width, nbins_x), info->tile_align_w);
   uint32_t bin_h = align(DIV_ROUND_UP(gmem->height, nbins_y), info->tile_align_h);
   if (bin_w > info->tile_max_w || bin_h > info->tile_max_h)
      return false;

   gmem->bin_w = bin_w;
   gmem->bin_h = bin_h;
   gmem->nbins_x = DIV_ROUND_UP(gmem->width, bin_w);
   gmem->nbins_y = DIV_ROUND_UP(gmem->height, bin_h);

   for (unsigned i = 0; i < g->color_count; i++) {
      if (!g->color[i].view)
         continue;
      g->color[i].gmem_base = align(total, gmem_align);
      total = g->color[i].gmem_base + (g->color[i].cpp << g->msaa) * bin_w * bin_h;
   }
   if (g->zs.view) {
      g->zs.gmem_base = align(total, gmem_align);
      total = g->zs.gmem_base + (g->zs.cpp << g->msaa) * bin_w * bin_h;
   }
   if (g->sep.view) {
      g->sep.gmem_base = align(total, gmem_align);
      total = g->sep.gmem_base + (g->sep.cpp << g->msaa) * bin_w * bin_h;
   }
   return total <= cmd->device->pdev->gmem_size;
}

static void
calc_gmem(struct fd4vk_cmd_buffer *cmd, struct fd4vk_gmem *gmem)
{
   const struct fd_dev_info *info = fd_dev_info_raw(&cmd->device->pdev->dev_id);
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   uint32_t nbins_x = 1, nbins_y = 1;

   gmem->minx = g->area.offset.x & ~(info->tile_align_w - 1);
   gmem->miny = g->area.offset.y & ~(info->tile_align_h - 1);
   gmem->width = g->area.offset.x + g->area.extent.width - gmem->minx;
   gmem->height = g->area.offset.y + g->area.extent.height - gmem->miny;

   while (align(DIV_ROUND_UP(gmem->width, nbins_x), info->tile_align_w) >
          info->tile_max_w)
      nbins_x++;
   while (align(DIV_ROUND_UP(gmem->height, nbins_y), info->tile_align_h) >
          info->tile_max_h)
      nbins_y++;
   while (!layout_gmem(cmd, gmem, nbins_x, nbins_y)) {
      if (nbins_y > nbins_x)
         nbins_x++;
      else
         nbins_y++;
   }
}

/* VSC pipes, as calculate_tiles(): each of the 8 covers maxpw x maxph
 * bins, a tile's visibility is entry n of its pipe's stream */
struct fd4vk_vsc {
   uint32_t maxpw, maxph, cols;
   struct {
      uint32_t x, y, w, h;
   } pipe[8];
};

/* Whether the pass can be binned, as use_hw_binning() */
static enum fd4vk_bin_reason
calc_vsc(const struct fd4vk_gmem *gmem, struct fd4vk_vsc *vsc)
{
   const uint32_t npipes = ARRAY_SIZE(vsc->pipe);
   uint32_t tpp_x = 1, tpp_y = 1;

   if (gmem->minx || gmem->miny)
      return FD4VK_BIN_AREA_OFFSET;
   if (gmem->nbins_x * gmem->nbins_y <= 2)
      return FD4VK_BIN_FEW_BINS;

   while (DIV_ROUND_UP(gmem->nbins_y, tpp_y) > npipes)
      tpp_y += 2;
   while (DIV_ROUND_UP(gmem->nbins_y, tpp_y) *
          DIV_ROUND_UP(gmem->nbins_x, tpp_x) > npipes)
      tpp_x += 1;

   memset(vsc, 0, sizeof(*vsc));
   vsc->maxpw = tpp_x;
   vsc->maxph = tpp_y;
   vsc->cols = DIV_ROUND_UP(gmem->nbins_x, tpp_x);

   uint32_t xoff = 0, yoff = 0;
   for (uint32_t i = 0; i < npipes; i++) {
      if (xoff >= gmem->nbins_x) {
         xoff = 0;
         yoff += tpp_y;
      }
      if (yoff >= gmem->nbins_y)
         break;
      vsc->pipe[i].x = xoff;
      vsc->pipe[i].y = yoff;
      vsc->pipe[i].w = MIN2(tpp_x, gmem->nbins_x - xoff);
      vsc->pipe[i].h = MIN2(tpp_y, gmem->nbins_y - yoff);
      xoff += tpp_x;
   }

   if (tpp_x * tpp_y > 32 || tpp_x > 15 || tpp_y > 15)
      return FD4VK_BIN_PIPE_LIMITS;
   return FD4VK_BIN_BINNED;
}

static void
fill_attachment(struct fd4vk_attachment *att, const VkRenderingAttachmentInfo *info,
                VkImageAspectFlags aspect)
{
   VK_FROM_HANDLE(fd4vk_image_view, view, info ? info->imageView : VK_NULL_HANDLE);

   memset(att, 0, sizeof(*att));
   if (!view)
      return;
   att->view = view;
   att->load = info->loadOp;
   att->store = info->storeOp;
   att->clear = info->clearValue;
   att->format = vk_format_to_pipe_format(view->vk.format);
   if (view->image->vk.samples > 1 && !util_format_is_depth_or_stencil(att->format))
      att->format = fd4vk_ms_format(att->format);
   /* Multisampled D16 is kept as Z24X8 (see the image layouts) */
   if (att->format == PIPE_FORMAT_Z16_UNORM &&
       view->image->layout.format == PIPE_FORMAT_Z24X8_UNORM)
      att->format = PIPE_FORMAT_Z24X8_UNORM;
   att->cpp = util_format_get_blocksize(att->format);
   if (info->resolveMode != VK_RESOLVE_MODE_NONE)
      att->resolve = fd4vk_image_view_from_handle(info->resolveImageView);
}

/* A view of one aspect of a depth/stencil attachment, as its plane */
static void
zs_plane_view(struct fd4vk_image_view *v, const struct fd4vk_image_view *iv,
              VkFormat format, VkImageAspectFlags aspect)
{
   const VkComponentMapping identity = { 0 };

   memset(v, 0, sizeof(*v));
   fd4vk_image_view_init(v, iv->image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, format,
                         aspect, iv->vk.base_mip_level, 1,
                         iv->vk.base_array_layer, iv->vk.layer_count, &identity);
   v->vk.format = format;
   v->vk.view_format = format;
   v->vk.aspects = aspect;
   v->vk.base_mip_level = iv->vk.base_mip_level;
   v->vk.level_count = 1;
   v->vk.base_array_layer = iv->vk.base_array_layer;
   v->vk.layer_count = iv->vk.layer_count;
   v->vk.extent = iv->vk.extent;
   v->image = iv->image;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                        const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   struct fd4vk_gfx_state *g = &cmd->gfx_state;

   /* Kept for fd4vk_cmd_split_pass() */
   g->info = *pRenderingInfo;
   g->info.pNext = NULL;
   g->info.colorAttachmentCount = MIN2(pRenderingInfo->colorAttachmentCount, FD4VK_MAX_RTS);
   for (unsigned i = 0; i < g->info.colorAttachmentCount; i++) {
      g->info_color[i] = pRenderingInfo->pColorAttachments[i];
      g->info_color[i].pNext = NULL;
   }
   g->info.pColorAttachments = g->info_color;
   if (pRenderingInfo->pDepthAttachment) {
      g->info_depth = *pRenderingInfo->pDepthAttachment;
      g->info_depth.pNext = NULL;
      g->info.pDepthAttachment = &g->info_depth;
   }
   if (pRenderingInfo->pStencilAttachment) {
      g->info_stencil = *pRenderingInfo->pStencilAttachment;
      g->info_stencil.pNext = NULL;
      g->info.pStencilAttachment = &g->info_stencil;
   }

   g->area = pRenderingInfo->renderArea;
   g->view_mask = pRenderingInfo->viewMask;
   g->layer_count = MAX2(pRenderingInfo->layerCount, 1);
   g->view_bo = NULL;
   if (g->view_mask) {
      uint32_t *map = fd4vk_cmd_upload(cmd, 16, 16, &g->view_bo, &g->view_off);
      if (map)
         memset(map, 0, 16);
      else
         g->view_bo = NULL;
   }
   util_dynarray_clear(&g->layer_clears);
   bool resuming = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;
   bool suspending = pRenderingInfo->flags & VK_RENDERING_SUSPENDING_BIT;
   g->color_count = MIN2(pRenderingInfo->colorAttachmentCount, FD4VK_MAX_RTS);
   for (unsigned i = 0; i < g->color_count; i++)
      fill_attachment(&g->color[i], &pRenderingInfo->pColorAttachments[i],
                      VK_IMAGE_ASPECT_COLOR_BIT);

   const VkRenderingAttachmentInfo *d = pRenderingInfo->pDepthAttachment;
   const VkRenderingAttachmentInfo *s = pRenderingInfo->pStencilAttachment;
   if (d && d->imageView == VK_NULL_HANDLE)
      d = NULL;
   if (s && s->imageView == VK_NULL_HANDLE)
      s = NULL;
   fill_attachment(&g->zs, d ? d : s, 0);
   g->has_depth = d != NULL;
   g->has_stencil = s != NULL;

   /* Separate stencil: depth as Z32_FLOAT, stencil in a GMEM buffer of its
    * own when the pass has it */
   memset(&g->sep, 0, sizeof(g->sep));
   const bool sep = g->zs.view &&
                    g->zs.view->image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
   if (sep) {
      struct fd4vk_image_view *uv = g->zs.view;
      zs_plane_view(&g->zs_plane_view, uv, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_ASPECT_DEPTH_BIT);
      g->zs.view = &g->zs_plane_view;
      g->zs.format = PIPE_FORMAT_Z32_FLOAT;
      g->zs.cpp = 4;
      if (s) {
         zs_plane_view(&g->sep_view, uv, VK_FORMAT_S8_UINT,
                       VK_IMAGE_ASPECT_STENCIL_BIT);
         g->sep.view = &g->sep_view;
         g->sep.format = PIPE_FORMAT_S8_UINT;
         g->sep.cpp = 1;
      }
   }

   /* Depth/stencil resolves (SAMPLE_ZERO): the aspects that resolve, as
    * components of the raw color format the resolve copies through */
   g->zs_resolve_comps = 0;
   if (g->zs.view) {
      bool d_res = d && d->resolveMode != VK_RESOLVE_MODE_NONE;
      bool s_res = s && s->resolveMode != VK_RESOLVE_MODE_NONE;
      g->zs.resolve = fd4vk_image_view_from_handle(
         d_res ? d->resolveImageView : s_res ? s->resolveImageView : VK_NULL_HANDLE);
      if (g->zs.format == PIPE_FORMAT_Z24_UNORM_S8_UINT)
         g->zs_resolve_comps = (d_res ? 0x7 : 0) | (s_res ? 0x8 : 0);
      else if (d_res)
         g->zs_resolve_comps = g->zs.format == PIPE_FORMAT_Z16_UNORM ? 0x1 : 0xf;
   }
   if (g->zs.view && g->zs.format == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
      /* Both aspects live in one GMEM buffer */
      if (!d)
         g->zs.load = VK_ATTACHMENT_LOAD_OP_LOAD;
      g->stencil_load = s ? s->loadOp : VK_ATTACHMENT_LOAD_OP_LOAD;
      g->stencil_store = s ? s->storeOp : VK_ATTACHMENT_STORE_OP_STORE;
      if (s)
         g->zs.clear.depthStencil.stencil = s->clearValue.depthStencil.stencil;
      if (!d) {
         g->zs.store = VK_ATTACHMENT_STORE_OP_STORE;
      }
   } else if (sep) {
      if (!d)
         g->zs.load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      if (!d)
         g->zs.store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      g->stencil_load = s ? s->loadOp : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      g->stencil_store = s ? s->storeOp : VK_ATTACHMENT_STORE_OP_DONT_CARE;
      if (s)
         g->zs.clear.depthStencil.stencil = s->clearValue.depthStencil.stencil;
   } else {
      g->stencil_load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      g->stencil_store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   }

   /* Sample count of the pass, from its attachments */
   g->msaa = 0;
   for (unsigned i = 0; i < g->color_count; i++) {
      if (g->color[i].view)
         g->msaa = msaa_value(g->color[i].view->image->vk.samples);
   }
   if (g->zs.view)
      g->msaa = msaa_value(g->zs.view->image->vk.samples);

   /* Split passes keep their contents in memory across the split */
   for (unsigned i = 0; i < g->color_count; i++) {
      if (resuming)
         g->color[i].load = VK_ATTACHMENT_LOAD_OP_LOAD;
      if (suspending)
         g->color[i].store = VK_ATTACHMENT_STORE_OP_STORE;
   }
   if (resuming)
      g->zs.load = g->stencil_load = VK_ATTACHMENT_LOAD_OP_LOAD;
   if (suspending)
      g->zs.store = g->stencil_store = VK_ATTACHMENT_STORE_OP_STORE;

   /* Record the pass into its own chunks */
   g->main_ring = cmd->ring;
   cmd->ring = NULL;
   cmd->cur_chunks = &g->pass_chunks;
   g->rendering = true;
   g->sample_count = 0;
   g->occ_count = 0;
   g->bin_ok = true;
   g->bin_reason = FD4VK_BIN_BINNED;
   if (cmd->device->no_binning)
      bin_fail(g, FD4VK_BIN_NOBIN);
   else if (g->view_mask)
      bin_fail(g, FD4VK_BIN_MULTIVIEW);
   else if (g->msaa)
      bin_fail(g, FD4VK_BIN_MSAA);
   g->bin_draws = 0;
   g->bin_ring = NULL;
   util_dynarray_clear(&g->bin_patches);
   if (g->active_occ.active)
      occlusion_pass_start(cmd, g->active_occ.bo, g->active_occ.offset);
}

/* MRT setup of a tile, as emit_mrt(): attachments at their GMEM bases */
static void
emit_gmem_mrts(struct fd_ringbuffer *ring, const struct fd4vk_attachment *atts,
               uint32_t count, uint32_t bin_w, bool decode_srgb, uint32_t msaa)
{
   for (unsigned i = 0; i < A4XX_MAX_RENDER_TARGETS; i++) {
      enum a4xx_color_fmt format = 0;
      enum a3xx_color_swap swap = WZYX;
      bool srgb = false;
      uint32_t stride = 0, base = 0;

      if (i < count && atts[i].view) {
         format = fd4_pipe2color(atts[i].format);
         swap = fd4_pipe2swap(atts[i].format);
         srgb = decode_srgb && util_format_is_srgb(atts[i].format);
         stride = (bin_w * atts[i].cpp) << msaa;
         base = atts[i].gmem_base;
      }

      OUT_PKT0(ring, REG_A4XX_RB_MRT_BUF_INFO(i), 3);
      OUT_RING(ring, A4XX_RB_MRT_BUF_INFO_COLOR_FORMAT(format) |
                        A4XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(2) |
                        A4XX_RB_MRT_BUF_INFO_COLOR_BUF_PITCH(stride) |
                        A4XX_RB_MRT_BUF_INFO_COLOR_SWAP(swap) |
                        COND(srgb, A4XX_RB_MRT_BUF_INFO_COLOR_SRGB));
      OUT_RING(ring, base);
      OUT_RING(ring, A4XX_RB_MRT_CONTROL3_STRIDE(stride));
   }
}

/* State of internal rect draws: no tests, no blending, full viewport */
static void
emit_internal_state(struct fd_ringbuffer *ring, uint32_t fb_w, uint32_t fb_h,
                    uint32_t comp_mask, uint32_t render_comps)
{
   OUT_PKT0(ring, REG_A4XX_RB_ALPHA_CONTROL, 1);
   OUT_RING(ring, A4XX_RB_ALPHA_CONTROL_ALPHA_TEST_FUNC(FUNC_ALWAYS));
   OUT_PKT0(ring, REG_A4XX_RB_STENCIL_CONTROL, 2);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_RB_DEPTH_CONTROL, 1);
   OUT_RING(ring, A4XX_RB_DEPTH_CONTROL_ZFUNC(FUNC_ALWAYS));
   OUT_PKT0(ring, REG_A4XX_GRAS_ALPHA_CONTROL, 1);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_GRAS_SU_MODE_CONTROL, 1);
   OUT_RING(ring, A4XX_GRAS_SU_MODE_CONTROL_LINEHALFWIDTH(0) |
                     A4XX_GRAS_SU_MODE_CONTROL_RENDERING_PASS);
   OUT_PKT0(ring, REG_A4XX_GRAS_CL_CLIP_CNTL, 1);
   OUT_RING(ring, 0x80000 | A4XX_GRAS_CL_CLIP_CNTL_ZERO_GB_SCALE_Z);
   OUT_PKT0(ring, REG_A4XX_PC_PRIM_VTX_CNTL, 2);
   OUT_RING(ring, A4XX_PC_PRIM_VTX_CNTL_PROVOKING_VTX_LAST);
   OUT_RING(ring, 0);

   OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_GRAS_CL_VPORT_XOFFSET_0, 6);
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_XOFFSET_0(fb_w / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_XSCALE_0(fb_w / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_YOFFSET_0(fb_h / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_YSCALE_0(fb_h / 2.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_ZOFFSET_0(0.0f));
   OUT_RING(ring, A4XX_GRAS_CL_VPORT_ZSCALE_0(1.0f));
   OUT_PKT0(ring, REG_A4XX_RB_VPORT_Z_CLAMP(0), 2);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0xffffffff);

   OUT_PKT0(ring, REG_A4XX_GRAS_SC_WINDOW_SCISSOR_BR, 2);
   OUT_RING(ring, A4XX_GRAS_SC_WINDOW_SCISSOR_BR_X(fb_w - 1) |
                     A4XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(fb_h - 1));
   OUT_RING(ring, A4XX_GRAS_SC_WINDOW_SCISSOR_TL_X(0) |
                     A4XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(0));

   for (unsigned i = 0; i < A4XX_MAX_RENDER_TARGETS; i++) {
      OUT_PKT0(ring, REG_A4XX_RB_MRT_CONTROL(i), 1);
      OUT_RING(ring, A4XX_RB_MRT_CONTROL_ROP_CODE(ROP_COPY) |
                        A4XX_RB_MRT_CONTROL_COMPONENT_ENABLE((comp_mask >> (4 * i)) & 0xf));
      OUT_PKT0(ring, REG_A4XX_RB_MRT_BLEND_CONTROL(i), 1);
      OUT_RING(ring, A4XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR(FACTOR_ONE) |
                        A4XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE(BLEND_DST_PLUS_SRC) |
                        A4XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR(FACTOR_ZERO) |
                        A4XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR(FACTOR_ONE) |
                        A4XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE(BLEND_DST_PLUS_SRC) |
                        A4XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR(FACTOR_ZERO));
   }
   OUT_PKT0(ring, REG_A4XX_RB_FS_OUTPUT, 1);
   OUT_RING(ring, A4XX_RB_FS_OUTPUT_INDEPENDENT_BLEND |
                     A4XX_RB_FS_OUTPUT_SAMPLE_MASK(0xffff));
   OUT_PKT0(ring, REG_A4XX_RB_RENDER_COMPONENTS, 1);
   OUT_RING(ring, render_comps);

   OUT_PKT0(ring, REG_A4XX_VFD_INDEX_OFFSET, 2);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
}

/* A rect from (x0, y0) to (x1, y1) in pixels of an fb_w x fb_h framebuffer,
 * with the internal pipeline's push constants */
static void
emit_rect(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
          struct fd4vk_pipeline *pipeline, uint32_t *push, uint32_t fb_w,
          uint32_t fb_h, VkRect2D rect, float depth)
{
   float *f = (float *)push;
   /* Not in the binning stream */
   if (cmd->gfx_state.rendering)
      bin_fail(&cmd->gfx_state, FD4VK_BIN_RECT);
   f[0] = rect.offset.x * 2.0f / fb_w - 1.0f;
   f[1] = rect.offset.y * 2.0f / fb_h - 1.0f;
   f[2] = (rect.offset.x + rect.extent.width) * 2.0f / fb_w - 1.0f;
   f[3] = (rect.offset.y + rect.extent.height) * 2.0f / fb_h - 1.0f;
   f[4] = depth;

   emit_consts(cmd, ring, SB4_VS_SHADER, NULL, pipeline, pipeline->vs, push);
   emit_immediates(ring, SB4_VS_SHADER, pipeline->vs);
   emit_vs_driver_params(ring, pipeline->vs, 0, 0, false);
   emit_consts(cmd, ring, SB4_FS_SHADER, NULL, pipeline, pipeline->fs, push);
   emit_immediates(ring, SB4_FS_SHADER, pipeline->fs);
   emit_vertex_bufs(cmd, ring, pipeline->vs);

   OUT_PKT3(ring, CP_DRAW_INDX_OFFSET, 3);
   OUT_RING(ring, draw_initiator(DI_PT_RECTLIST, DI_SRC_SEL_AUTO_INDEX, 1));
   OUT_RING(ring, 1);
   OUT_RING(ring, 2);
}

/* Pack a clear color into the raw dwords the FS outputs for a format */
static void
clear_color_raw(enum pipe_format format, const VkClearColorValue *c,
                uint32_t out[4])
{
   memcpy(out, c->uint32, 16);
   (void)format;
}

/* Clear attachments in GMEM over a rect; cmask: color attachments, zs:
 * VK_IMAGE_ASPECT_DEPTH/STENCIL bits */
static void
emit_gmem_clear(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
                uint32_t fb_w, uint32_t fb_h, VkRect2D rect, uint32_t cmask,
                const VkClearColorValue *colors, VkImageAspectFlags zs,
                float depth, uint32_t stencil)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   struct fd4vk_pipeline *pipeline =
      fd4vk_pipeline_from_handle(cmd->device->clear_pipeline);
   struct fd4vk_mrt mrts[FD4VK_MAX_RTS] = { 0 };
   uint32_t push[FD4VK_MAX_PUSH_CONSTANTS / 4] = { 0 };
   uint32_t comps = 0, nr = MAX2(g->color_count, 1);

   for (unsigned i = 0; i < g->color_count; i++) {
      if (!g->color[i].view)
         continue;
      mrts[i].format = g->color[i].format;
      /* as the tile's RB_MRT_BUF_INFO: sRGB attachments encode */
      mrts[i].decode_srgb = true;
      if (cmask & (1 << i)) {
         comps |= 0xf << (4 * i);
         clear_color_raw(g->color[i].format, &colors[i], &push[8 + 4 * i]);
      }
   }

   emit_program(ring, pipeline->vs, pipeline->fs, nr, mrts, false, cmd->gfx_state.msaa, false);
   emit_internal_state(ring, fb_w, fb_h, comps, comps);

   if (zs) {
      bool d = zs & VK_IMAGE_ASPECT_DEPTH_BIT, s = zs & VK_IMAGE_ASPECT_STENCIL_BIT;
      OUT_PKT0(ring, REG_A4XX_RB_DEPTH_CONTROL, 1);
      OUT_RING(ring, A4XX_RB_DEPTH_CONTROL_ZFUNC(FUNC_ALWAYS) |
                        COND(d, A4XX_RB_DEPTH_CONTROL_Z_TEST_ENABLE |
                                   A4XX_RB_DEPTH_CONTROL_Z_WRITE_ENABLE));
      OUT_PKT0(ring, REG_A4XX_RB_STENCIL_CONTROL, 2);
      OUT_RING(ring, COND(s, A4XX_RB_STENCIL_CONTROL_STENCIL_ENABLE |
                                A4XX_RB_STENCIL_CONTROL_STENCIL_ENABLE_BF |
                                A4XX_RB_STENCIL_CONTROL_FUNC(FUNC_ALWAYS) |
                                A4XX_RB_STENCIL_CONTROL_ZPASS(STENCIL_REPLACE) |
                                A4XX_RB_STENCIL_CONTROL_FAIL(STENCIL_REPLACE) |
                                A4XX_RB_STENCIL_CONTROL_ZFAIL(STENCIL_REPLACE) |
                                A4XX_RB_STENCIL_CONTROL_FUNC_BF(FUNC_ALWAYS) |
                                A4XX_RB_STENCIL_CONTROL_ZPASS_BF(STENCIL_REPLACE) |
                                A4XX_RB_STENCIL_CONTROL_FAIL_BF(STENCIL_REPLACE) |
                                A4XX_RB_STENCIL_CONTROL_ZFAIL_BF(STENCIL_REPLACE)));
      OUT_RING(ring, COND(s, A4XX_RB_STENCIL_CONTROL2_STENCIL_BUFFER));
      OUT_PKT0(ring, REG_A4XX_RB_STENCILREFMASK, 2);
      OUT_RING(ring, 0xff000000 | A4XX_RB_STENCILREFMASK_STENCILREF(stencil) |
                        A4XX_RB_STENCILREFMASK_STENCILMASK(0xff) |
                        A4XX_RB_STENCILREFMASK_STENCILWRITEMASK(0xff));
      OUT_RING(ring, 0xff000000 | A4XX_RB_STENCILREFMASK_BF_STENCILREF(stencil) |
                        A4XX_RB_STENCILREFMASK_BF_STENCILMASK(0xff) |
                        A4XX_RB_STENCILREFMASK_BF_STENCILWRITEMASK(0xff));
   }

   /* The rect's z is the depth clear value only when depth is cleared: a
    * clear value the pass does not use may be outside [0, 1], and the rect
    * would be clipped away */
   emit_rect(cmd, ring, pipeline, push, fb_w, fb_h, rect,
             (zs & VK_IMAGE_ASPECT_DEPTH_BIT) ? depth : 0.0f);
}

/* Multisampled separate stencil: GMEM loads and stores of its 8-bit
 * samples go wrong (and break the pass's depth), so they run with GMEM set
 * up single-sampled on the buffer's 4 bytes per pixel; off: to single-
 * sampled, else back to the pass's samples */
static void
emit_sep_msaa(struct fd_ringbuffer *ring, uint32_t msaa,
              enum a3xx_render_mode mode, bool off)
{
   if (!msaa)
      return;
   uint32_t m = off ? 0 : msaa;
   OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
   OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(mode) | GRAS_SC_MSAA(m) |
                     A4XX_GRAS_SC_CONTROL_RASTER_MODE(1));
   OUT_PKT0(ring, REG_A4XX_RB_MSAA_CONTROL, 1);
   OUT_RING(ring, m ? (m << 14) : A4XX_RB_MSAA_CONTROL_DISABLE);
   OUT_PKT0(ring, 0x2382, 1);
   OUT_RING(ring, m);
}

/* Load an attachment from memory into GMEM for the tile, as
 * emit_mem2gmem_surf(): texel fetches of the attachment written as color */
static void
emit_gmem_restore(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring,
                  const struct fd4vk_attachment *att, uint32_t bin_w,
                  uint32_t fb_w, uint32_t fb_h, VkRect2D rect)
{
   struct fd4vk_image_view *iv = att->view;
   enum pipe_format format = att->format;
   enum pipe_format tex_format = format;
   unsigned kind = 0;

   /* Multisampled S8: one RGBA8 texel (4 sample bytes) per pixel, GMEM set
    * up single-sampled (see emit_sep_msaa()) */
   const bool s8_ms = format == PIPE_FORMAT_S8_UINT && iv->image->vk.samples > 1;
   uint32_t msaa = s8_ms ? 0 : cmd->gfx_state.msaa;
   if (s8_ms) {
      format = tex_format = PIPE_FORMAT_R8G8B8A8_UNORM;
   } else if (format == PIPE_FORMAT_S8_UINT) {
      tex_format = PIPE_FORMAT_R8_UNORM;
   } else if (util_format_is_depth_or_stencil(format)) {
      tex_format = format == PIPE_FORMAT_Z16_UNORM ? PIPE_FORMAT_R8G8_UNORM
                                                   : PIPE_FORMAT_R8G8B8A8_UNORM;
   } else {
      format = util_format_linear(format);
      tex_format = format;
      kind = util_format_is_pure_uint(format) ? 1
             : util_format_is_pure_sint(format) ? 2 : 0;
   }

   struct fd4vk_pipeline *pipeline =
      fd4vk_pipeline_from_handle(cmd->device->restore_pipeline[kind]);
   struct fd4vk_attachment one = *att;
   one.format = format;
   if (s8_ms)
      one.cpp = 4;
   struct fd4vk_mrt mrt = { .format = util_format_is_depth_or_stencil(format)
                                         ? tex_format : format };

   emit_gmem_mrts(ring, &one, 1, bin_w, false, msaa);
   emit_program(ring, pipeline->vs, pipeline->fs, 1, &mrt, false, msaa, false);
   emit_internal_state(ring, fb_w, fb_h, 0xf, 0xf);

   /* The attachment as a 2D texture */
   const struct fdl_layout *l = fd4vk_image_plane_layout(iv->image, iv->layout_plane);
   uint32_t lvl = iv->vk.base_mip_level;
   struct fd4vk_image_view tex = *iv;
   tex.astc_srgb = false;
   tex.tex[0] = A4XX_TEX_CONST_0_FMT(fd4_pipe2tex(tex_format)) |
                A4XX_TEX_CONST_0_TYPE(A4XX_TEX_2D) |
                fd4_tex_swiz(tex_format, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y,
                             PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W);
   const uint32_t samples = s8_ms ? 1 : iv->image->vk.samples;
   tex.tex[1] = A4XX_TEX_CONST_1_WIDTH(u_minify(iv->image->vk.extent.width, lvl) *
                                       samples) |
                A4XX_TEX_CONST_1_HEIGHT(u_minify(iv->image->vk.extent.height, lvl));
   tex.tex[2] = A4XX_TEX_CONST_2_PITCHALIGN(l->pitchalign - 5) |
                A4XX_TEX_CONST_2_PITCH(fdl_pitch(l, lvl));
   tex.tex[3] = 0;
   tex.tex4 = 0;
   const struct fd4vk_sampler nearest = {
      .samp = {
         A4XX_TEX_SAMP_0_XY_MAG(A4XX_TEX_NEAREST) |
            A4XX_TEX_SAMP_0_XY_MIN(A4XX_TEX_NEAREST) |
            A4XX_TEX_SAMP_0_WRAP_S(A4XX_TEX_CLAMP_TO_EDGE) |
            A4XX_TEX_SAMP_0_WRAP_T(A4XX_TEX_CLAMP_TO_EDGE) |
            A4XX_TEX_SAMP_0_WRAP_R(A4XX_TEX_REPEAT),
         0,
      },
   };
   struct fd4vk_bound bound;
   memset(&bound, 0, sizeof(bound));
   bound.tex[0].iview = &tex;
   bound.samp[0] = (struct fd4vk_sampler *)&nearest;
   emit_textures(cmd, ring, SB4_FS_TEX, REG_A4XX_TPL1_TP_FS_BORDER_COLOR_BASE_ADDR,
                 pipeline->fs, pipeline, &bound);

   /* One draw per sample, each writing only its sample */
   for (uint32_t smp = 0; smp < samples; smp++) {
      uint32_t push[FD4VK_MAX_PUSH_CONSTANTS / 4] = { 0 };
      push[5] = samples;
      push[6] = smp;
      if (samples > 1) {
         OUT_PKT0(ring, REG_A4XX_RB_FS_OUTPUT, 1);
         OUT_RING(ring, A4XX_RB_FS_OUTPUT_INDEPENDENT_BLEND |
                           A4XX_RB_FS_OUTPUT_SAMPLE_MASK(1u << smp));
      }
      emit_rect(cmd, ring, pipeline, push, fb_w, fb_h, rect, 0.0f);
   }
}

/* Write a tile of an attachment from GMEM to memory, as emit_gmem2mem_surf() */
static void
emit_gmem_resolve(struct fd_ringbuffer *ring, const struct fd4vk_attachment *att,
                  struct fd4vk_image_view *iv, uint32_t msaa)
{
   enum pipe_format format = att->format;
   uint32_t lvl = iv->vk.base_mip_level;

   /* a resolve writes the destination's own format */
   if (iv->image->vk.samples == 1 && msaa)
      format = vk_format_to_pipe_format(iv->vk.format);
   if (!util_format_is_depth_or_stencil(format))
      format = util_format_linear(format);
   else if (format == PIPE_FORMAT_S8_UINT)
      format = PIPE_FORMAT_R8_UNORM;
   else
      format = format == PIPE_FORMAT_Z16_UNORM ? PIPE_FORMAT_R8G8_UNORM
                                               : PIPE_FORMAT_R8G8B8A8_UNORM;
   const struct fdl_layout *l = fd4vk_image_plane_layout(iv->image, iv->layout_plane);

   bool resolve = msaa && iv->image->vk.samples == 1;
   /* Multisampled S8 is copied as one RGBA8 texel per pixel (its 4 sample
    * bytes), with GMEM set up single-sampled (see emit_sep_msaa()) */
   if (att->format == PIPE_FORMAT_S8_UINT && iv->image->vk.samples > 1) {
      format = PIPE_FORMAT_R8G8B8A8_UNORM;
      msaa = 0;
   }

   OUT_PKT0(ring, REG_A4XX_RB_COPY_CONTROL, 4);
   /* bits 0-1: GMEM samples, bit 6: resolve to fewer samples (blob
    * A4xBltDevice::HwExecStore) */
   OUT_RING(ring, msaa | COND(resolve, 0x40) |
                     A4XX_RB_COPY_CONTROL_MODE(RB_COPY_RESOLVE) |
                     A4XX_RB_COPY_CONTROL_GMEM_BASE(att->gmem_base));
   OUT_RELOC(ring, iv->image->plane_mem[iv->layout_plane]->bo, iv->offset, 0, 0);
   OUT_RING(ring, A4XX_RB_COPY_DEST_PITCH_PITCH(fdl_pitch(l, lvl)));
   OUT_RING(ring, A4XX_RB_COPY_DEST_INFO_TILE(TILE4_LINEAR) |
                     A4XX_RB_COPY_DEST_INFO_FORMAT(fd4_pipe2color(format)) |
                     A4XX_RB_COPY_DEST_INFO_COMPONENT_ENABLE(0xf) |
                     A4XX_RB_COPY_DEST_INFO_ENDIAN(ENDIAN_NONE) |
                     A4XX_RB_COPY_DEST_INFO_SWAP(fd4_pipe2swap(format)));

   OUT_PKT3(ring, CP_DRAW_INDX_OFFSET, 3);
   OUT_RING(ring, draw_initiator(DI_PT_RECTLIST, DI_SRC_SEL_AUTO_INDEX, 1));
   OUT_RING(ring, 1);
   OUT_RING(ring, 2);
}

static void
emit_tile_depth(struct fd_ringbuffer *ring, const struct fd4vk_gfx_state *g,
                uint32_t bin_w)
{
   if (g->zs.view) {
      OUT_PKT0(ring, REG_A4XX_RB_DEPTH_INFO, 3);
      OUT_RING(ring, A4XX_RB_DEPTH_INFO_DEPTH_BASE(g->zs.gmem_base) |
                        A4XX_RB_DEPTH_INFO_DEPTH_FORMAT(fd4_pipe2depth(g->zs.format)));
      OUT_RING(ring, A4XX_RB_DEPTH_PITCH(g->zs.cpp * bin_w *
                                         (1 << g->msaa)));
      OUT_RING(ring, A4XX_RB_DEPTH_PITCH2(g->zs.cpp * bin_w *
                                          (1 << g->msaa)));
   } else {
      OUT_PKT0(ring, REG_A4XX_RB_DEPTH_INFO, 3);
      OUT_RING(ring, 0);
      OUT_RING(ring, 0);
      OUT_RING(ring, 0);
   }
   OUT_PKT0(ring, REG_A4XX_RB_STENCIL_INFO, 2);
   if (g->zs.view && g->sep.view) {
      OUT_RING(ring, A4XX_RB_STENCIL_INFO_SEPARATE_STENCIL |
                        A4XX_RB_STENCIL_INFO_STENCIL_BASE(g->sep.gmem_base));
      OUT_RING(ring, A4XX_RB_STENCIL_PITCH(g->sep.cpp * bin_w * (1 << g->msaa)));
   } else {
      OUT_RING(ring, 0);
      OUT_RING(ring, 0);
   }
   OUT_PKT0(ring, REG_A4XX_GRAS_DEPTH_CONTROL, 1);
   OUT_RING(ring, A4XX_GRAS_DEPTH_CONTROL_FORMAT(
                     g->zs.view ? fd4_pipe2depth(g->zs.format) : DEPTH4_NONE));
}

/* Whether the copy engine can resolve this attachment: not the formats
 * multisampled images keep in a wider format, and not integer formats
 * (Vulkan wants sample 0, the hardware averages) */
static bool
needs_shader_resolve(const struct fd4vk_attachment *att)
{
   enum pipe_format real = vk_format_to_pipe_format(att->resolve->vk.format);
   return !util_format_is_depth_or_stencil(att->format) &&
          (att->format != real || util_format_is_pure_integer(att->format));
}

/* comps: the components of dst written (the others are loaded) */
static void
shader_resolve_mode(struct fd4vk_cmd_buffer *cmd, struct fd4vk_image_view *ms,
                    struct fd4vk_image_view *dst, VkRect2D area, int32_t dx,
                    int32_t dy, uint32_t comps, bool sample0)
{
   enum pipe_format dfmt = vk_format_to_pipe_format(dst->vk.format);
   unsigned kind = util_format_is_pure_uint(dfmt) ? 1
                   : util_format_is_pure_sint(dfmt) ? 2 : 0;
   uint32_t all = BITFIELD_MASK(util_format_get_nr_components(dfmt));
   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = fd4vk_image_view_to_handle(dst),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = (comps & all) == all ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                     : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   fd4vk_CmdBeginRendering(fd4vk_cmd_buffer_to_handle(cmd), &ri);

   struct fd4vk_pipeline *pipeline =
      fd4vk_pipeline_from_handle(cmd->device->resolve_pipeline[kind]);
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 2400);
   if (ring) {
      uint32_t fb_w = area.offset.x + area.extent.width;
      uint32_t fb_h = area.offset.y + area.extent.height;
      struct fd4vk_mrt mrt = { .format = dfmt, .decode_srgb = true };
      emit_program(ring, pipeline->vs, pipeline->fs, 1, &mrt, false, 0, false);
      emit_internal_state(ring, fb_w, fb_h, comps & 0xf, 0xf);
      const struct fd4vk_sampler nearest = {
         .samp = {
            A4XX_TEX_SAMP_0_XY_MAG(A4XX_TEX_NEAREST) |
               A4XX_TEX_SAMP_0_XY_MIN(A4XX_TEX_NEAREST) |
               A4XX_TEX_SAMP_0_WRAP_S(A4XX_TEX_CLAMP_TO_EDGE) |
               A4XX_TEX_SAMP_0_WRAP_T(A4XX_TEX_CLAMP_TO_EDGE) |
               A4XX_TEX_SAMP_0_WRAP_R(A4XX_TEX_REPEAT),
            0,
         },
      };
      struct fd4vk_bound bound;
      memset(&bound, 0, sizeof(bound));
      bound.tex[0].iview = ms;
      bound.samp[0] = (struct fd4vk_sampler *)&nearest;
      emit_textures(cmd, ring, SB4_FS_TEX, REG_A4XX_TPL1_TP_FS_BORDER_COLOR_BASE_ADDR,
                    pipeline->fs, pipeline, &bound);
      uint32_t push[FD4VK_MAX_PUSH_CONSTANTS / 4] = { 0 };
      push[5] = dx;
      push[6] = dy;
      push[7] = sample0;
      emit_rect(cmd, ring, pipeline, push, fb_w, fb_h, area, 0.0f);
   }
   fd4vk_CmdEndRendering(fd4vk_cmd_buffer_to_handle(cmd));
}

/* comps: the components of dst written (the others are loaded); float
 * formats average the samples */
static void
shader_resolve(struct fd4vk_cmd_buffer *cmd, struct fd4vk_image_view *ms,
               struct fd4vk_image_view *dst, VkRect2D area, int32_t dx,
               int32_t dy, uint32_t comps)
{
   shader_resolve_mode(cmd, ms, dst, area, dx, dy, comps, false);
}

/* A depth/stencil view's texels as a raw unsigned color format */
static void
raw_zs_view(struct fd4vk_image_view *v, const struct fd4vk_image_view *iv)
{
   const VkComponentMapping identity = { 0 };
   VkFormat f = iv->vk.format == VK_FORMAT_D16_UNORM ? VK_FORMAT_R16_UINT
                                                     : VK_FORMAT_R8G8B8A8_UINT;

   memset(v, 0, sizeof(*v));
   fd4vk_image_view_init(v, iv->image, VK_IMAGE_VIEW_TYPE_2D, f,
                         VK_IMAGE_ASPECT_COLOR_BIT, iv->vk.base_mip_level, 1,
                         iv->vk.base_array_layer, 1, &identity);
   v->vk.format = f;
   v->vk.base_mip_level = iv->vk.base_mip_level;
   v->vk.base_array_layer = iv->vk.base_array_layer;
   v->image = iv->image;
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   struct fd4vk_gmem gmem;
   struct fd4vk_image_view *sres_ms[FD4VK_MAX_RTS], *sres_dst[FD4VK_MAX_RTS];
   unsigned sres_count = 0;
   VkRect2D sres_area = g->area;
   struct fd4vk_image_view zres_ms, zres_dst, sres_s_ms, sres_s_dst;
   uint32_t zres_comps = 0;
   bool sres_s = false;

   if (!g->rendering)
      return;

   /* A query going on past the pass ends its samples here */
   occlusion_pass_end(cmd, false);
   g->rendering = false;

   /* Back to the main command stream */
   cmd->cur_chunks = &cmd->chunks;
   cmd->ring = g->main_ring;

   if (!g->area.extent.width || !g->area.extent.height || !gfx_meta_get(cmd))
      goto out;

   /* Multisampled GMEM stores and resolves copy nothing at all when the
    * scissor starts on an odd pixel: they start at the even pixel before
    * the render area then, the attachments are loaded for it, and the
    * resolves (which would write the extra pixel) run as draws */
   const bool odd_area = g->msaa && ((g->area.offset.x | g->area.offset.y) & 1);

   /* Resolves the copy engine cannot do run as draws after the pass, from
    * the samples stored raw */
   for (unsigned i = 0; i < g->color_count; i++) {
      if (g->color[i].view && g->color[i].resolve &&
          (odd_area || needs_shader_resolve(&g->color[i]))) {
         sres_ms[sres_count] = g->color[i].view;
         sres_dst[sres_count++] = g->color[i].resolve;
         g->color[i].store = VK_ATTACHMENT_STORE_OP_STORE;
         g->color[i].resolve = NULL;
      }
   }
   /* Depth/stencil: the copy engine averages, Vulkan's SAMPLE_ZERO wants
    * sample 0 */
   bool zres_d16 = false;
   if (g->zs.view && g->zs.resolve && g->zs.view->image->vk.samples > 1) {
      if (g->zs.view->image->vk.format == VK_FORMAT_D16_UNORM) {
         /* Kept as Z24X8: sample 0 as normalized depth, written to D16
          * through an R16_UNORM view */
         const VkComponentMapping identity = { 0 };
         struct fd4vk_image_view *iv = g->zs.view, *rv = g->zs.resolve;
         memset(&zres_ms, 0, sizeof(zres_ms));
         fd4vk_image_view_init(&zres_ms, iv->image, VK_IMAGE_VIEW_TYPE_2D,
                               VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT,
                               iv->vk.base_mip_level, 1, iv->vk.base_array_layer,
                               1, &identity);
         zres_ms.vk.format = VK_FORMAT_D16_UNORM;
         zres_ms.vk.base_mip_level = iv->vk.base_mip_level;
         zres_ms.vk.base_array_layer = iv->vk.base_array_layer;
         zres_ms.image = iv->image;
         memset(&zres_dst, 0, sizeof(zres_dst));
         fd4vk_image_view_init(&zres_dst, rv->image, VK_IMAGE_VIEW_TYPE_2D,
                               VK_FORMAT_R16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                               rv->vk.base_mip_level, 1, rv->vk.base_array_layer,
                               1, &identity);
         zres_dst.vk.format = VK_FORMAT_R16_UNORM;
         zres_dst.vk.base_mip_level = rv->vk.base_mip_level;
         zres_dst.vk.base_array_layer = rv->vk.base_array_layer;
         zres_dst.image = rv->image;
         zres_comps = 0x1;
         zres_d16 = true;
      } else {
         raw_zs_view(&zres_ms, g->zs.view);
         raw_zs_view(&zres_dst, g->zs.resolve);
         zres_comps = g->zs_resolve_comps;
      }
      if (g->sep.view && g->info.pStencilAttachment &&
          g->info.pStencilAttachment->resolveMode != VK_RESOLVE_MODE_NONE) {
         /* Separate stencil: sample 0 of the S8 plane, as R8_UINT */
         zs_plane_view(&sres_s_ms, g->sep.view, VK_FORMAT_R8_UINT,
                       VK_IMAGE_ASPECT_STENCIL_BIT);
         zs_plane_view(&sres_s_dst, g->zs.resolve, VK_FORMAT_R8_UINT,
                       VK_IMAGE_ASPECT_STENCIL_BIT);
         sres_s = true;
      }
      g->zs.store = g->stencil_store = VK_ATTACHMENT_STORE_OP_STORE;
      g->zs.resolve = NULL;
   }

   calc_gmem(cmd, &gmem);
   uint32_t fb_w = g->area.offset.x + g->area.extent.width;
   uint32_t fb_h = g->area.offset.y + g->area.extent.height;
   unsigned pass_ibs = 0;
   list_for_each_entry(struct fd4vk_cs_chunk, chunk, &g->pass_chunks, link)
      pass_ibs += fd_ringbuffer_cmd_count(chunk->ring);

   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 512);
   if (!ring)
      goto out;

   if (!cmd->restored) {
      emit_restore(ring);
      cmd->restored = true;
   }
   if (!cmd->gfx_restored) {
      emit_gfx_restore(ring, cmd->device);
      cmd->gfx_restored = true;
   }

   /* Flush earlier transfers and compute before reading attachments */
   OUT_PKT3(ring, CP_EVENT_WRITE, 1);
   OUT_RING(ring, CACHE_FLUSH);
   OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A4XX_UCHE_INVALIDATE0, 2);
   OUT_RING(ring, 0x00000000);
   OUT_RING(ring, 0x00000012);

   /* Texture counts may have been changed by compute */
   OUT_PKT0(ring, REG_A4XX_TPL1_TP_TEX_COUNT, 1);
   OUT_RING(ring, A4XX_TPL1_TP_TEX_COUNT_VS(16));
   OUT_PKT0(ring, REG_A4XX_TPL1_TP_FS_TEX_COUNT, 1);
   OUT_RING(ring, A4XX_TPL1_TP_FS_TEX_COUNT_FS(16));

   OUT_PKT0(ring, REG_A4XX_VSC_BIN_SIZE, 1);
   OUT_RING(ring, A4XX_VSC_BIN_SIZE_WIDTH(gmem.bin_w) |
                     A4XX_VSC_BIN_SIZE_HEIGHT(gmem.bin_h));
   OUT_PKT0(ring, REG_A4XX_RB_FRAME_BUFFER_DIMENSION, 1);
   OUT_RING(ring, A4XX_RB_FRAME_BUFFER_DIMENSION_WIDTH(fb_w) |
                     A4XX_RB_FRAME_BUFFER_DIMENSION_HEIGHT(fb_h));
   OUT_PKT0(ring, REG_A4XX_PC_VSTREAM_CONTROL, 1);
   OUT_RING(ring, 0);

   struct fd4vk_vsc vsc;
   struct fd_bo *vsc_bo = cmd->device->vsc_pipe_bo;
   enum fd4vk_bin_reason reason =
      !g->bin_ok         ? g->bin_reason
      : !g->bin_draws    ? FD4VK_BIN_NO_DRAWS
      : g->sample_count  ? FD4VK_BIN_QUERY
      : !vsc_bo          ? FD4VK_BIN_NOBIN
                         : calc_vsc(&gmem, &vsc);
   bool binning = reason == FD4VK_BIN_BINNED;
   if (binning) {
      /* The pass's draws use the visibility streams */
      util_dynarray_foreach(&g->bin_patches, struct fd4vk_bin_patch, p)
         *p->dw = p->initiator | CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY);

      /* update_vsc_pipe() */
      OUT_PKT0(ring, REG_A4XX_VSC_SIZE_ADDRESS, 1);
      OUT_RELOC(ring, vsc_bo, 0, 0, 0);
      OUT_PKT0(ring, REG_A4XX_VSC_PIPE_CONFIG_REG(0), 8);
      for (unsigned i = 0; i < 8; i++)
         OUT_RING(ring, A4XX_VSC_PIPE_CONFIG_REG_X(vsc.pipe[i].x) |
                           A4XX_VSC_PIPE_CONFIG_REG_Y(vsc.pipe[i].y) |
                           A4XX_VSC_PIPE_CONFIG_REG_W(vsc.pipe[i].w) |
                           A4XX_VSC_PIPE_CONFIG_REG_H(vsc.pipe[i].h));
      OUT_PKT0(ring, REG_A4XX_VSC_PIPE_DATA_ADDRESS_REG(0), 8);
      for (unsigned i = 0; i < 8; i++)
         OUT_RELOC(ring, vsc_bo, FD4VK_VSC_PIPE_OFFSET(i), 0, 0);
      OUT_PKT0(ring, REG_A4XX_VSC_PIPE_DATA_LENGTH_REG(0), 8);
      for (unsigned i = 0; i < 8; i++)
         OUT_RING(ring, FD4VK_VSC_PIPE_SIZE - 32);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);

      emit_tile_depth(ring, g, gmem.bin_w);
      OUT_PKT0(ring, REG_A4XX_RB_MSAA_CONTROL, 1);
      OUT_RING(ring, A4XX_RB_MSAA_CONTROL_DISABLE);
      OUT_PKT0(ring, 0x2382, 1);
      OUT_RING(ring, 0);

      /* fd4_emit_tile_init(), emit_binning_pass() */
      OUT_PKT0(ring, REG_A4XX_RB_MODE_CONTROL, 1);
      OUT_RING(ring, A4XX_RB_MODE_CONTROL_WIDTH(gmem.bin_w) |
                        A4XX_RB_MODE_CONTROL_HEIGHT(gmem.bin_h));
      OUT_PKT0(ring, REG_A4XX_RB_RENDER_CONTROL, 1);
      OUT_RING(ring, A4XX_RB_RENDER_CONTROL_BINNING_PASS |
                        A4XX_RB_RENDER_CONTROL_DISABLE_COLOR_PIPE | 0x8);

      OUT_PKT0(ring, REG_A4XX_PC_BINNING_COMMAND, 1);
      OUT_RING(ring, A4XX_PC_BINNING_COMMAND_BINNING_ENABLE);
      OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
      OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(RB_TILING_PASS) |
                        GRAS_SC_MSAA(0) | A4XX_GRAS_SC_CONTROL_RASTER_MODE(0));
      OUT_PKT0(ring, REG_A4XX_RB_FRAME_BUFFER_DIMENSION, 1);
      OUT_RING(ring, A4XX_RB_FRAME_BUFFER_DIMENSION_WIDTH(fb_w) |
                        A4XX_RB_FRAME_BUFFER_DIMENSION_HEIGHT(fb_h));
      OUT_PKT0(ring, REG_A4XX_RB_BIN_OFFSET, 1);
      OUT_RING(ring, A4XX_RB_BIN_OFFSET_X(0) | A4XX_RB_BIN_OFFSET_Y(0));
      OUT_PKT0(ring, REG_A4XX_GRAS_SC_SCREEN_SCISSOR_TL, 2);
      OUT_RING(ring, A4XX_GRAS_SC_SCREEN_SCISSOR_TL_X(0) |
                        A4XX_GRAS_SC_SCREEN_SCISSOR_TL_Y(0));
      OUT_RING(ring, A4XX_GRAS_SC_SCREEN_SCISSOR_BR_X(gmem.width - 1) |
                        A4XX_GRAS_SC_SCREEN_SCISSOR_BR_Y(gmem.height - 1));
      for (unsigned i = 0; i < A4XX_MAX_RENDER_TARGETS; i++) {
         OUT_PKT0(ring, REG_A4XX_RB_MRT_CONTROL(i), 1);
         OUT_RING(ring, A4XX_RB_MRT_CONTROL_ROP_CODE(ROP_CLEAR) |
                           A4XX_RB_MRT_CONTROL_COMPONENT_ENABLE(0xf));
      }
      const uint32_t view_const[4] = { 0 };
      emit_const_direct(ring, SB4_VS_SHADER, 0, 4, view_const);

      list_for_each_entry(struct fd4vk_cs_chunk, chunk, &g->bin_chunks, link) {
         if (chunk->ring->cur != chunk->ring->start)
            fd4vk_cmd_add_ref(cmd, chunk->ring);
      }
      ring = fd4vk_cs_reserve(cmd, 512);
      if (!ring)
         goto out;

      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
      OUT_PKT0(ring, REG_A4XX_PC_BINNING_COMMAND, 1);
      OUT_RING(ring, 0);
      OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
      OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
                        GRAS_SC_MSAA(0) | A4XX_GRAS_SC_CONTROL_RASTER_MODE(0));
      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
   }

   /* Multiview: the pass again for every view, on the view's layer.
    * Layered passes: draws reach only layer 0 (nothing writes gl_Layer),
    * the other layers get their load op clears and vkCmdClearAttachments
    * rects */
   uint32_t view_mask = g->view_mask ? g->view_mask : 1;
   if (!g->view_mask) {
      bool load_clear = false;
      for (unsigned i = 0; i < g->color_count; i++)
         load_clear |= g->color[i].view && g->color[i].load == VK_ATTACHMENT_LOAD_OP_CLEAR;
      load_clear |= g->zs.view && (g->zs.load == VK_ATTACHMENT_LOAD_OP_CLEAR ||
                                   g->stencil_load == VK_ATTACHMENT_LOAD_OP_CLEAR);
      load_clear |= g->sep.view && g->stencil_load == VK_ATTACHMENT_LOAD_OP_CLEAR;
      for (uint32_t l = 1; l < MIN2(g->layer_count, 32); l++) {
         bool used = load_clear;
         util_dynarray_foreach(&g->layer_clears, struct fd4vk_layer_clear, lc)
            used |= l >= lc->first && l - lc->first < lc->count;
         if (used)
            view_mask |= 1u << l;
      }
   }
   uint32_t nviews = util_bitcount(view_mask);
   uint32_t ntiles = gmem.nbins_x * gmem.nbins_y * nviews;

   /* Per-tile occlusion sample areas */
   struct fd_bo *samples_bo = NULL;
   uint32_t samples_off = 0, samples_stride = g->sample_count * 128;
   if (g->sample_count) {
      uint8_t *map = fd4vk_cmd_upload(cmd, samples_stride * ntiles, 128,
                                      &samples_bo, &samples_off);
      if (!map)
         goto out;
      memset(map, 0, samples_stride * ntiles);
   }

   struct fd4vk_image_view *orig_views[FD4VK_MAX_RTS + 2];
   struct fd4vk_image_view layer_views[FD4VK_MAX_RTS + 2];
   for (unsigned i = 0; i < g->color_count; i++)
      orig_views[i] = g->color[i].view;
   orig_views[FD4VK_MAX_RTS] = g->zs.view;
   orig_views[FD4VK_MAX_RTS + 1] = g->sep.view;
   uint32_t view_idx = 0;

   VkClearColorValue colors[FD4VK_MAX_RTS];
   uint32_t clear_mask = 0;
   for (unsigned i = 0; i < g->color_count; i++) {
      colors[i] = g->color[i].clear.color;
      if (g->color[i].view && g->color[i].load == VK_ATTACHMENT_LOAD_OP_CLEAR)
         clear_mask |= 1 << i;
   }
   VkImageAspectFlags zs_clear = 0;
   bool zs_restore = false;
   if (g->zs.view) {
      bool combined = g->zs.format == PIPE_FORMAT_Z24_UNORM_S8_UINT;
      bool d_clear = g->has_depth && g->zs.load == VK_ATTACHMENT_LOAD_OP_CLEAR;
      bool s_clear = (combined || g->sep.view) && g->has_stencil &&
                     g->stencil_load == VK_ATTACHMENT_LOAD_OP_CLEAR;
      if (d_clear)
         zs_clear |= VK_IMAGE_ASPECT_DEPTH_BIT;
      if (s_clear)
         zs_clear |= VK_IMAGE_ASPECT_STENCIL_BIT;
      /* A partial clear needs the other aspect from memory */
      zs_restore = g->zs.load == VK_ATTACHMENT_LOAD_OP_LOAD ||
                   (combined && g->stencil_load == VK_ATTACHMENT_LOAD_OP_LOAD &&
                    g->has_stencil);
   }
   bool zs_store = g->zs.view && (g->zs.store == VK_ATTACHMENT_STORE_OP_STORE ||
                                  (!g->sep.view &&
                                   g->stencil_store == VK_ATTACHMENT_STORE_OP_STORE));
   bool sep_restore = g->sep.view && g->stencil_load == VK_ATTACHMENT_LOAD_OP_LOAD;
   bool sep_store = g->sep.view && g->stencil_store == VK_ATTACHMENT_STORE_OP_STORE;

   u_foreach_bit(view, view_mask) {
   const bool replay = g->view_mask || view == 0;
   /* The attachments at layer base + view */
   for (unsigned i = 0; i <= FD4VK_MAX_RTS + 1; i++) {
      struct fd4vk_attachment *a = i == FD4VK_MAX_RTS + 1 ? &g->sep
                                   : i == FD4VK_MAX_RTS ? &g->zs
                                   : i < g->color_count ? &g->color[i] : NULL;
      if (!a || !orig_views[i])
         continue;
      layer_views[i] = *orig_views[i];
      layer_views[i].offset +=
         (uint64_t)view * fdl_layer_stride(fd4vk_image_plane_layout(
                                              orig_views[i]->image,
                                              orig_views[i]->layout_plane),
                                           orig_views[i]->vk.base_mip_level);
      a->view = &layer_views[i];
   }

   for (uint32_t ty = 0; ty < gmem.nbins_y; ty++) {
      for (uint32_t tx = 0; tx < gmem.nbins_x; tx++) {
         uint32_t x1 = gmem.minx + tx * gmem.bin_w;
         uint32_t y1 = gmem.miny + ty * gmem.bin_h;
         uint32_t x2 = MIN2(x1 + gmem.bin_w, fb_w) - 1;
         uint32_t y2 = MIN2(y1 + gmem.bin_h, fb_h) - 1;
         VkRect2D tile = { { x1, y1 }, { x2 - x1 + 1, y2 - y1 + 1 } };

         ring = fd4vk_cs_reserve(cmd, 6000);
         if (!ring)
            goto out;

         emit_tile_depth(ring, g, gmem.bin_w);

         if (samples_bo) {
            OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
            OUT_RING(ring, 0);
            OUT_PKT0(ring, REG_AXXX_CP_SCRATCH_REG4, 1);
            OUT_RELOC(ring, samples_bo,
                      samples_off + ((view_idx * gmem.nbins_y + ty) *
                                     gmem.nbins_x + tx) * samples_stride,
                      0, 0);
         }

         OUT_PKT3(ring, CP_SET_BIN, 3);
         OUT_RING(ring, 0x00000000);
         OUT_RING(ring, CP_SET_BIN_1_X1(x1) | CP_SET_BIN_1_Y1(y1));
         OUT_RING(ring, CP_SET_BIN_2_X2(x2) | CP_SET_BIN_2_Y2(y2));

         OUT_PKT0(ring, REG_A4XX_RB_BIN_OFFSET, 1);
         OUT_RING(ring, A4XX_RB_BIN_OFFSET_X(x1) | A4XX_RB_BIN_OFFSET_Y(y1));
         /* Only the render area: tiles start aligned, and their resolves
          * must not write the pixels around it */
         OUT_PKT0(ring, REG_A4XX_GRAS_SC_SCREEN_SCISSOR_TL, 2);
         OUT_RING(ring, A4XX_GRAS_SC_SCREEN_SCISSOR_TL_X(MAX2(x1, g->area.offset.x)) |
                           A4XX_GRAS_SC_SCREEN_SCISSOR_TL_Y(MAX2(y1, g->area.offset.y)));
         OUT_RING(ring, A4XX_GRAS_SC_SCREEN_SCISSOR_BR_X(x2) |
                           A4XX_GRAS_SC_SCREEN_SCISSOR_BR_Y(y2));
         OUT_PKT0(ring, REG_A4XX_RB_MODE_CONTROL, 1);
         OUT_RING(ring, A4XX_RB_MODE_CONTROL_WIDTH(gmem.bin_w) |
                           A4XX_RB_MODE_CONTROL_HEIGHT(gmem.bin_h) |
                           A4XX_RB_MODE_CONTROL_ENABLE_GMEM);
         OUT_PKT0(ring, REG_A4XX_RB_RENDER_CONTROL, 1);
         OUT_RING(ring, 0x8);
         OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
         OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
                           GRAS_SC_MSAA(g->msaa) |
                           A4XX_GRAS_SC_CONTROL_RASTER_MODE(1));
         OUT_PKT0(ring, REG_A4XX_RB_MSAA_CONTROL, 1);
         /* samples in bits 14-15, disable 12; 0x2382 takes them too */
         OUT_RING(ring, g->msaa ? (g->msaa << 14)
                                : A4XX_RB_MSAA_CONTROL_DISABLE);
         OUT_PKT0(ring, 0x2382, 1);
         OUT_RING(ring, g->msaa);

         /* Loads */
         for (unsigned i = 0; i < g->color_count; i++) {
            if (g->color[i].view &&
                (g->color[i].load == VK_ATTACHMENT_LOAD_OP_LOAD ||
                 (odd_area && g->color[i].store == VK_ATTACHMENT_STORE_OP_STORE)))
               emit_gmem_restore(cmd, ring, &g->color[i], gmem.bin_w, fb_w,
                                 fb_h, tile);
         }
         if (zs_restore || (odd_area && zs_store))
            emit_gmem_restore(cmd, ring, &g->zs, gmem.bin_w, fb_w, fb_h, tile);
         if (sep_restore || (odd_area && sep_store)) {
            emit_sep_msaa(ring, g->msaa, RB_RENDERING_PASS, true);
            emit_gmem_restore(cmd, ring, &g->sep, gmem.bin_w, fb_w, fb_h, tile);
            emit_sep_msaa(ring, g->msaa, RB_RENDERING_PASS, false);
         }

         /* Clears, over the render area */
         emit_gmem_mrts(ring, g->color, g->color_count, gmem.bin_w, true, g->msaa);
         if (clear_mask || zs_clear)
            emit_gmem_clear(cmd, ring, fb_w, fb_h, g->area, clear_mask, colors,
                            zs_clear, g->zs.clear.depthStencil.depth,
                            g->zs.clear.depthStencil.stencil);

         OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
         OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
                           GRAS_SC_MSAA(g->msaa) |
                           A4XX_GRAS_SC_CONTROL_RASTER_MODE(0));

         /* gl_ViewIndex for the pass's shaders (c0.x) */
         const uint32_t view_const[4] = { g->view_mask ? view : 0, 0, 0, 0 };
         emit_const_direct(ring, SB4_VS_SHADER, 0, 4, view_const);
         emit_const_direct(ring, SB4_FS_SHADER, 0, 4, view_const);
         if (g->view_bo) {
            OUT_PKT3(ring, CP_MEM_WRITE, 5);
            OUT_RELOC(ring, g->view_bo, g->view_off, 0, 0);
            for (unsigned i = 0; i < 4; i++)
               OUT_RING(ring, view_const[i]);
            OUT_PKT3(ring, CP_WAIT_MEM_WRITES, 1);
            OUT_RING(ring, 0);
            OUT_PKT3(ring, CP_WAIT_FOR_ME, 1);
            OUT_RING(ring, 0);
         }

         if (binning && replay) {
            /* fd4_emit_tile_renderprep(): the tile's visibility stream */
            uint32_t p = (ty / vsc.maxph) * vsc.cols + tx / vsc.maxpw;
            uint32_t n = (ty - vsc.pipe[p].y) * vsc.pipe[p].w +
                         (tx - vsc.pipe[p].x);
            OUT_PKT3(ring, CP_EVENT_WRITE, 1);
            OUT_RING(ring, HLSQ_FLUSH);
            OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
            OUT_RING(ring, 0);
            OUT_PKT0(ring, REG_A4XX_PC_VSTREAM_CONTROL, 1);
            OUT_RING(ring, A4XX_PC_VSTREAM_CONTROL_SIZE(vsc.pipe[p].w * vsc.pipe[p].h) |
                              A4XX_PC_VSTREAM_CONTROL_N(n));
            OUT_PKT3(ring, CP_SET_BIN_DATA, 2);
            OUT_RELOC(ring, vsc_bo, FD4VK_VSC_PIPE_OFFSET(p), 0, 0);
            OUT_RELOC(ring, vsc_bo, p * 4, 0, 0);
            OUT_PKT3(ring, CP_SET_BIN, 3);
            OUT_RING(ring, 0x00000000);
            OUT_RING(ring, CP_SET_BIN_1_X1(x1) | CP_SET_BIN_1_Y1(y1));
            OUT_RING(ring, CP_SET_BIN_2_X2(x2) | CP_SET_BIN_2_Y2(y2));
         }

         /* The pass, called from the submit's primary ring */
         if (replay) {
            list_for_each_entry(struct fd4vk_cs_chunk, chunk, &g->pass_chunks, link) {
               if (chunk->ring->cur != chunk->ring->start)
                  fd4vk_cmd_add_ref(cmd, chunk->ring);
            }
         } else {
            util_dynarray_foreach(&g->layer_clears, struct fd4vk_layer_clear, lc) {
               if (view < lc->first || view - lc->first >= lc->count)
                  continue;
               ring = fd4vk_cs_reserve(cmd, 2000);
               if (!ring)
                  goto out;
               emit_gmem_clear(cmd, ring, fb_w, fb_h, lc->rect, lc->cmask,
                               lc->colors, lc->zs, lc->depth, lc->stencil);
            }
         }
         ring = fd4vk_cs_reserve(cmd, 4000);
         if (!ring)
            goto out;

         /* Stores */
         if (odd_area) {
            OUT_PKT0(ring, REG_A4XX_GRAS_SC_SCREEN_SCISSOR_TL, 1);
            OUT_RING(ring, A4XX_GRAS_SC_SCREEN_SCISSOR_TL_X(MAX2(x1, g->area.offset.x) & ~1u) |
                              A4XX_GRAS_SC_SCREEN_SCISSOR_TL_Y(MAX2(y1, g->area.offset.y) & ~1u));
         }
         OUT_PKT0(ring, REG_A4XX_RB_DEPTH_CONTROL, 1);
         OUT_RING(ring, A4XX_RB_DEPTH_CONTROL_ZFUNC(FUNC_NEVER));
         OUT_PKT0(ring, REG_A4XX_RB_STENCIL_CONTROL, 2);
         OUT_RING(ring, 0);
         OUT_RING(ring, 0);
         OUT_PKT0(ring, REG_A4XX_GRAS_SU_MODE_CONTROL, 1);
         OUT_RING(ring, A4XX_GRAS_SU_MODE_CONTROL_LINEHALFWIDTH(0));
         OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
         OUT_RING(ring, 0);
         OUT_PKT0(ring, REG_A4XX_GRAS_CL_CLIP_CNTL, 1);
         OUT_RING(ring, 0x80000);
         OUT_PKT0(ring, REG_A4XX_GRAS_CL_VPORT_XOFFSET_0, 6);
         OUT_RING(ring, A4XX_GRAS_CL_VPORT_XOFFSET_0(fb_w / 2.0f));
         OUT_RING(ring, A4XX_GRAS_CL_VPORT_XSCALE_0(fb_w / 2.0f));
         OUT_RING(ring, A4XX_GRAS_CL_VPORT_YOFFSET_0(fb_h / 2.0f));
         OUT_RING(ring, A4XX_GRAS_CL_VPORT_YSCALE_0(fb_h / 2.0f));
         OUT_RING(ring, A4XX_GRAS_CL_VPORT_ZOFFSET_0(0.0f));
         OUT_RING(ring, A4XX_GRAS_CL_VPORT_ZSCALE_0(1.0f));
         OUT_PKT0(ring, REG_A4XX_RB_RENDER_CONTROL, 1);
         OUT_RING(ring, A4XX_RB_RENDER_CONTROL_DISABLE_COLOR_PIPE | 0xa);
         OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
         OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RESOLVE_PASS) |
                           GRAS_SC_MSAA(g->msaa) |
                           A4XX_GRAS_SC_CONTROL_RASTER_MODE(1));
         OUT_PKT0(ring, REG_A4XX_PC_PRIM_VTX_CNTL, 1);
         OUT_RING(ring, A4XX_PC_PRIM_VTX_CNTL_PROVOKING_VTX_LAST);
         OUT_PKT0(ring, REG_A4XX_GRAS_ALPHA_CONTROL, 1);
         OUT_RING(ring, 0x00000002);
         OUT_PKT0(ring, REG_A4XX_GRAS_SC_WINDOW_SCISSOR_BR, 2);
         OUT_RING(ring, A4XX_GRAS_SC_WINDOW_SCISSOR_BR_X(fb_w - 1) |
                           A4XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(fb_h - 1));
         OUT_RING(ring, A4XX_GRAS_SC_WINDOW_SCISSOR_TL_X(0) |
                           A4XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(0));
         OUT_PKT0(ring, REG_A4XX_VFD_INDEX_OFFSET, 2);
         OUT_RING(ring, 0);
         OUT_RING(ring, 0);

         struct fd4vk_pipeline *clear =
            fd4vk_pipeline_from_handle(cmd->device->clear_pipeline);
         emit_program(ring, clear->vs, clear->fs, 0, NULL, false, g->msaa, false);
         uint32_t push[FD4VK_MAX_PUSH_CONSTANTS / 4] = { 0 };
         float *f = (float *)push;
         f[0] = -1.0f; f[1] = -1.0f; f[2] = 1.0f; f[3] = 1.0f;
         emit_consts(cmd, ring, SB4_VS_SHADER, NULL, clear, clear->vs, push);
         emit_immediates(ring, SB4_VS_SHADER, clear->vs);
         emit_vs_driver_params(ring, clear->vs, 0, 0, false);
         emit_vertex_bufs(cmd, ring, clear->vs);

         if (zs_store)
            emit_gmem_resolve(ring, &g->zs, g->zs.view, g->msaa);
         if (sep_store) {
            emit_sep_msaa(ring, g->msaa, RB_RESOLVE_PASS, true);
            emit_gmem_resolve(ring, &g->sep, g->sep.view, g->msaa);
            emit_sep_msaa(ring, g->msaa, RB_RESOLVE_PASS, false);
         }
         if (g->zs.resolve)
            emit_gmem_resolve(ring, &g->zs, g->zs.resolve, g->msaa);
         for (unsigned i = 0; i < g->color_count; i++) {
            if (g->color[i].view &&
                g->color[i].store == VK_ATTACHMENT_STORE_OP_STORE)
               emit_gmem_resolve(ring, &g->color[i], g->color[i].view, g->msaa);
            if (g->color[i].resolve)
               emit_gmem_resolve(ring, &g->color[i], g->color[i].resolve,
                                 g->msaa);
         }

         OUT_PKT0(ring, REG_A4XX_GRAS_SC_CONTROL, 1);
         OUT_RING(ring, A4XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
                           GRAS_SC_MSAA(g->msaa) |
                           A4XX_GRAS_SC_CONTROL_RASTER_MODE(0));
      }
   }
   view_idx++;
   }

   for (unsigned i = 0; i < g->color_count; i++)
      g->color[i].view = orig_views[i];
   g->zs.view = orig_views[FD4VK_MAX_RTS];
   g->sep.view = orig_views[FD4VK_MAX_RTS + 1];

   /* Let the resolves land before anything else touches RB state */
   ring = fd4vk_cs_reserve(cmd, 16);
   if (ring) {
      OUT_PKT3(ring, CP_EVENT_WRITE, 1);
      OUT_RING(ring, CACHE_FLUSH);
      OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
      OUT_RING(ring, 0);
      if (binning) {
         OUT_PKT0(ring, REG_A4XX_PC_VSTREAM_CONTROL, 1);
         OUT_RING(ring, 0);
      }
   }

   /* Add up the occlusion samples */
   for (unsigned i = 0; samples_bo && i < g->occ_count; i++) {
      if (g->occ[i].end < 0)
         continue;
      fd4vk_meta_query_resolve(cmd, samples_bo, samples_off,
                               ntiles, samples_stride,
                               g->occ[i].start * 128, g->occ[i].end * 128,
                               g->occ[i].bo, g->occ[i].offset, g->occ[i].final);
      /* Multiview: the query takes one slot per view; the first has the
       * samples of all views, the others 0 */
      if (g->occ[i].final && g->view_mask) {
         for (uint32_t k = 1; k < util_bitcount(g->view_mask); k++) {
            ring = fd4vk_cs_reserve(cmd, 16);
            if (!ring)
               break;
            OUT_PKT3(ring, CP_EVENT_WRITE, 1);
            OUT_RING(ring, CACHE_FLUSH);
            OUT_PKT3(ring, CP_WAIT_FOR_IDLE, 1);
            OUT_RING(ring, 0);
            OUT_PKT3(ring, CP_MEM_WRITE, 5);
            OUT_RELOC(ring, g->occ[i].bo, g->occ[i].offset + k * FD4VK_QUERY_SLOT, 0, 0);
            OUT_RING(ring, 0);
            OUT_RING(ring, 0);
            OUT_RING(ring, 1);
            OUT_RING(ring, 0);
         }
      }
   }

out:
   /* The pass chunks stay alive with the command buffer */
   list_splicetail(&g->pass_chunks, &cmd->retired_chunks);
   list_inithead(&g->pass_chunks);
   list_splicetail(&g->bin_chunks, &cmd->retired_chunks);
   list_inithead(&g->bin_chunks);
   g->bin_ring = NULL;

   for (unsigned i = 0; i < sres_count; i++)
      shader_resolve(cmd, sres_ms[i], sres_dst[i], sres_area, 0, 0, 0xf);
   if (zres_comps)
      shader_resolve_mode(cmd, &zres_ms, &zres_dst, sres_area, 0, 0, zres_comps,
                          zres_d16);
   if (sres_s)
      shader_resolve_mode(cmd, &sres_s_ms, &sres_s_dst, sres_area, 0, 0, 0x1,
                          false);
}

/* vkCmdClearAttachments: clear draws inside the pass */
VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t count,
                          const VkClearAttachment *pAttachments,
                          uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   VkClearColorValue colors[FD4VK_MAX_RTS] = { 0 };
   uint32_t cmask = 0;
   VkImageAspectFlags zs = 0;
   float depth = 0.0f;
   uint32_t stencil = 0;

   if (!g->rendering || !gfx_meta_get(cmd))
      return;

   for (uint32_t i = 0; i < count; i++) {
      const VkClearAttachment *a = &pAttachments[i];
      if (a->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
         if (a->colorAttachment < g->color_count) {
            cmask |= 1 << a->colorAttachment;
            colors[a->colorAttachment] = a->clearValue.color;
         }
      } else {
         zs |= a->aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
         depth = a->clearValue.depthStencil.depth;
         stencil = a->clearValue.depthStencil.stencil;
      }
   }
   if (!g->has_depth)
      zs &= ~VK_IMAGE_ASPECT_DEPTH_BIT;
   if (!g->has_stencil)
      zs &= ~VK_IMAGE_ASPECT_STENCIL_BIT;

   /* An active occlusion query does not count the clear's samples: its
    * counting stops here and goes on after the clear */
   const bool occ_pause = g->active_occ.active && g->occ_count < ARRAY_SIZE(g->occ);
   if (occ_pause)
      occlusion_pass_end(cmd, false);

   uint32_t fb_w = g->area.offset.x + g->area.extent.width;
   uint32_t fb_h = g->area.offset.y + g->area.extent.height;
   for (uint32_t r = 0; r < rectCount; r++) {
      const VkClearRect *cr = &pRects[r];
      /* Layers past 0 of a layered pass: cleared with their tiles */
      if (!g->view_mask && cr->baseArrayLayer + cr->layerCount > 1) {
         struct fd4vk_layer_clear lc = {
            .rect = cr->rect, .first = MAX2(cr->baseArrayLayer, 1),
            .count = cr->baseArrayLayer + cr->layerCount - MAX2(cr->baseArrayLayer, 1),
            .cmask = cmask, .zs = zs, .depth = depth, .stencil = stencil,
         };
         memcpy(lc.colors, colors, sizeof(lc.colors));
         util_dynarray_append(&g->layer_clears, struct fd4vk_layer_clear, lc);
      }
      if (!g->view_mask && cr->baseArrayLayer > 0)
         continue;
      struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 2000);
      if (!ring)
         return;
      emit_gmem_clear(cmd, ring, fb_w, fb_h, cr->rect, cmask, colors, zs,
                      depth, stencil);
   }

   if (occ_pause)
      occlusion_pass_start(cmd, g->active_occ.bo, g->active_occ.offset);
}

/* Blits and resolves */

static void
blit_layer(struct fd4vk_cmd_buffer *cmd, struct fd4vk_image *src,
           uint32_t src_level, uint32_t src_layer, struct fd4vk_image *dst,
           uint32_t dst_level, uint32_t dst_layer, const VkOffset3D *so,
           const VkOffset3D *dofs, VkFilter filter, float src_w)
{
   struct fd4vk_gfx_state *g = &cmd->gfx_state;
   const VkComponentMapping identity = { 0 };
   struct fd4vk_image_view sview, dview;
   enum pipe_format dfmt = vk_format_to_pipe_format(dst->vk.format);
   unsigned kind = util_format_is_pure_uint(dfmt) ? 1
                   : util_format_is_pure_sint(dfmt) ? 2 : 0;

   memset(&sview, 0, sizeof(sview));
   memset(&dview, 0, sizeof(dview));
   bool src3d = src_w >= 0.0f && !kind;
   fd4vk_image_view_init(&sview, src,
                         src3d ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D,
                         src->vk.format, VK_IMAGE_ASPECT_COLOR_BIT, src_level, 1,
                         src3d ? 0 : src_layer, 1, &identity);
   fd4vk_image_view_init(&dview, dst, VK_IMAGE_VIEW_TYPE_2D, dst->vk.format,
                         VK_IMAGE_ASPECT_COLOR_BIT, dst_level, 1, dst_layer, 1,
                         &identity);
   dview.vk.format = dst->vk.format;
   dview.vk.base_mip_level = dst_level;
   dview.image = dst;

   int32_t dx0 = MIN2(dofs[0].x, dofs[1].x), dx1 = MAX2(dofs[0].x, dofs[1].x);
   int32_t dy0 = MIN2(dofs[0].y, dofs[1].y), dy1 = MAX2(dofs[0].y, dofs[1].y);
   if (dx1 <= dx0 || dy1 <= dy0)
      return;

   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = fd4vk_image_view_to_handle(&dview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { dx0, dy0 }, { dx1 - dx0, dy1 - dy0 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   fd4vk_CmdBeginRendering(fd4vk_cmd_buffer_to_handle(cmd), &ri);

   struct fd4vk_pipeline *pipeline =
      fd4vk_pipeline_from_handle(src3d ? cmd->device->blit3d_pipeline
                                       : cmd->device->blit_pipeline[kind]);
   struct fd_ringbuffer *ring = fd4vk_cs_reserve(cmd, 2400);
   const struct ir3_shader_variant *bfp = pipeline->fs;
   if (sview.astc_srgb) {
      const struct ir3_shader_key key = { .has_per_samp = true, .fastc_srgb = 1 };
      bfp = gfx_variant(cmd->device, pipeline->fs_shader, &key);
      if (!bfp) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         ring = NULL;
      }
   }
   if (ring) {
      uint32_t fb_w = dx1, fb_h = dy1;
      struct fd4vk_mrt mrt = { .format = dfmt, .decode_srgb = true };
      emit_program(ring, pipeline->vs, bfp, 1, &mrt, false, cmd->gfx_state.msaa, false);
      emit_internal_state(ring, fb_w, fb_h, 0xf, 0xf);

      bool linear = filter == VK_FILTER_LINEAR && !kind;
      struct fd4vk_sampler samp = {
         .samp = {
            A4XX_TEX_SAMP_0_XY_MAG(linear ? A4XX_TEX_LINEAR : A4XX_TEX_NEAREST) |
               A4XX_TEX_SAMP_0_XY_MIN(linear ? A4XX_TEX_LINEAR : A4XX_TEX_NEAREST) |
               A4XX_TEX_SAMP_0_WRAP_S(A4XX_TEX_CLAMP_TO_EDGE) |
               A4XX_TEX_SAMP_0_WRAP_T(A4XX_TEX_CLAMP_TO_EDGE) |
               A4XX_TEX_SAMP_0_WRAP_R(A4XX_TEX_CLAMP_TO_EDGE),
            0,
         },
      };
      struct fd4vk_bound bound;
      memset(&bound, 0, sizeof(bound));
      bound.tex[0].iview = &sview;
      bound.samp[0] = &samp;
      emit_textures(cmd, ring, SB4_FS_TEX, REG_A4XX_TPL1_TP_FS_BORDER_COLOR_BASE_ADDR,
                    pipeline->fs, pipeline, &bound);

      /* uv = fragcoord * scale + bias, from dst offsets to src offsets */
      float sw = u_minify(src->vk.extent.width, src_level);
      float sh = u_minify(src->vk.extent.height, src_level);
      float kx = (float)(so[1].x - so[0].x) / (dofs[1].x - dofs[0].x);
      float ky = (float)(so[1].y - so[0].y) / (dofs[1].y - dofs[0].y);
      uint32_t push[FD4VK_MAX_PUSH_CONSTANTS / 4] = { 0 };
      float *f = (float *)push;
      f[8] = kx / sw;
      f[9] = ky / sh;
      f[10] = (so[0].x - dofs[0].x * kx) / sw;
      f[11] = (so[0].y - dofs[0].y * ky) / sh;
      f[5] = src_w;
      emit_rect(cmd, ring, pipeline, push, fb_w, fb_h, ri.renderArea, 0.0f);
   }

   fd4vk_CmdEndRendering(fd4vk_cmd_buffer_to_handle(cmd));
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdBlitImage2(VkCommandBuffer commandBuffer,
                    const VkBlitImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(fd4vk_image, dst, pInfo->dstImage);

   if (!gfx_meta_get(cmd))
      return;

   for (uint32_t r = 0; r < pInfo->regionCount; r++) {
      const VkImageBlit2 *b = &pInfo->pRegions[r];
      bool src3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
      bool dst3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
      uint32_t layers = dst3d
         ? (uint32_t)abs(b->dstOffsets[1].z - b->dstOffsets[0].z)
         : vk_image_subresource_layer_count(&dst->vk, &b->dstSubresource);

      for (uint32_t l = 0; l < layers; l++) {
         uint32_t dl, sl;
         float sw = -1.0f;
         if (dst3d) {
            int32_t dz0 = MIN2(b->dstOffsets[0].z, b->dstOffsets[1].z);
            dl = dz0 + l;
            /* nearest source slice for this destination slice, measured
             * from dstOffsets[0], so a reversed range mirrors in z */
            float t = (dl + 0.5f - b->dstOffsets[0].z) /
                      (float)(b->dstOffsets[1].z - b->dstOffsets[0].z);
            float sz = b->srcOffsets[0].z +
                       t * (b->srcOffsets[1].z - b->srcOffsets[0].z);
            sl = src3d ? (uint32_t)CLAMP(sz, 0, src->vk.extent.depth - 1)
                       : b->srcSubresource.baseArrayLayer + l;
            /* linear: sample between the slices, normalized */
            if (src3d && pInfo->filter == VK_FILTER_LINEAR)
               sw = sz / u_minify(src->vk.extent.depth, b->srcSubresource.mipLevel);
         } else {
            dl = b->dstSubresource.baseArrayLayer + l;
            sl = src3d ? (uint32_t)MIN2(b->srcOffsets[0].z, b->srcOffsets[1].z) + l
                       : b->srcSubresource.baseArrayLayer + l;
         }
         blit_layer(cmd, src, b->srcSubresource.mipLevel, sl, dst,
                    b->dstSubresource.mipLevel, dl, b->srcOffsets,
                    b->dstOffsets, pInfo->filter, sw);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
fd4vk_CmdResolveImage2(VkCommandBuffer commandBuffer,
                       const VkResolveImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(fd4vk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(fd4vk_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(fd4vk_image, dst, pInfo->dstImage);

   /* Multisampled: load the samples into GMEM and resolve them on the way
    * out, as a resolve attachment does */
   if (src->vk.samples > 1) {
      const VkComponentMapping identity = { 0 };
      for (uint32_t i = 0; i < pInfo->regionCount; i++) {
         const VkImageResolve2 *r = &pInfo->pRegions[i];
         const VkImageSubresourceRange range = {
            .aspectMask = r->srcSubresource.aspectMask,
            .baseMipLevel = r->srcSubresource.mipLevel,
            .levelCount = 1,
            .baseArrayLayer = r->srcSubresource.baseArrayLayer,
            .layerCount = r->srcSubresource.layerCount,
         };
         uint32_t layers = vk_image_subresource_layer_count(&src->vk, &range);
         for (uint32_t l = 0; l < layers; l++) {
            struct fd4vk_image_view sview, dview;
            memset(&sview, 0, sizeof(sview));
            memset(&dview, 0, sizeof(dview));
            fd4vk_image_view_init(&sview, src, VK_IMAGE_VIEW_TYPE_2D, src->vk.format,
                                  VK_IMAGE_ASPECT_COLOR_BIT, r->srcSubresource.mipLevel,
                                  1, r->srcSubresource.baseArrayLayer + l, 1, &identity);
            sview.vk.format = src->vk.format;
            sview.vk.base_mip_level = r->srcSubresource.mipLevel;
            sview.image = src;
            fd4vk_image_view_init(&dview, dst, VK_IMAGE_VIEW_TYPE_2D, dst->vk.format,
                                  VK_IMAGE_ASPECT_COLOR_BIT, r->dstSubresource.mipLevel,
                                  1, r->dstSubresource.baseArrayLayer + l, 1, &identity);
            dview.vk.format = dst->vk.format;
            dview.vk.base_mip_level = r->dstSubresource.mipLevel;
            dview.image = dst;

            enum pipe_format sfmt = vk_format_to_pipe_format(src->vk.format);
            if (fd4vk_ms_format(sfmt) != sfmt || util_format_is_pure_integer(sfmt)) {
               if (gfx_meta_get(cmd))
                  shader_resolve(cmd, &sview, &dview,
                                 (VkRect2D) { { r->dstOffset.x, r->dstOffset.y },
                                              { r->extent.width, r->extent.height } },
                                 r->srcOffset.x - r->dstOffset.x,
                                 r->srcOffset.y - r->dstOffset.y, 0xf);
               continue;
            }
            VkRenderingAttachmentInfo att = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = fd4vk_image_view_to_handle(&sview),
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
               .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
               .resolveImageView = fd4vk_image_view_to_handle(&dview),
               .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            };
            VkRenderingInfo ri = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = { { r->dstOffset.x, r->dstOffset.y },
                               { r->extent.width, r->extent.height } },
               .layerCount = 1,
               .colorAttachmentCount = 1,
               .pColorAttachments = &att,
            };
            fd4vk_CmdBeginRendering(commandBuffer, &ri);
            fd4vk_CmdEndRendering(commandBuffer);
         }
      }
      (void)cmd;
      return;
   }

   /* Single-sampled, so a resolve is a copy */
   VkImageCopy2 regions[16];
   uint32_t n = MIN2(pInfo->regionCount, 16);
   for (uint32_t i = 0; i < n; i++) {
      const VkImageResolve2 *r = &pInfo->pRegions[i];
      regions[i] = (VkImageCopy2) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = r->srcSubresource,
         .srcOffset = r->srcOffset,
         .dstSubresource = r->dstSubresource,
         .dstOffset = r->dstOffset,
         .extent = r->extent,
      };
   }
   const VkCopyImageInfo2 copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = pInfo->srcImage,
      .srcImageLayout = pInfo->srcImageLayout,
      .dstImage = pInfo->dstImage,
      .dstImageLayout = pInfo->dstImageLayout,
      .regionCount = n,
      .pRegions = regions,
   };
   fd4vk_CmdCopyImage2(commandBuffer, &copy);
}

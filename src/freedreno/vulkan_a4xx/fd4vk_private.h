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
#include "vk_ycbcr_conversion.h"

#include "util/list.h"
#include "util/u_dynarray.h"
#include "util/simple_mtx.h"

#include "drm/freedreno_drmif.h"
#include "drm/freedreno_ringbuffer.h"
#include "common/freedreno_dev_info.h"
#include "fdl/freedreno_layout.h"

#include "fd4vk_entrypoints.h"

#define FD4VK_API_VERSION VK_MAKE_VERSION(1, 3, VK_HEADER_VERSION)

/* Size of each command stream chunk of a command buffer */
#define FD4VK_CS_CHUNK (64 * 1024)

/* Push constant space, in bytes: maxPushConstantsSize is 128, internal
 * draws use more */
#define FD4VK_MAX_PUSH_CONSTANTS 256

#define FD4VK_MAX_RTS 8

/* Bytes per query of a query pool: 64-bit result, 64-bit availability */
#define FD4VK_QUERY_SLOT 16

/* Binning: the size words of the 8 VSC pipes, then each pipe's visibility
 * stream (as the A4xx GL driver's vsc_size_mem and vsc_pipe_bo[]) */
#define FD4VK_VSC_PIPE_SIZE 0x40000
#define FD4VK_VSC_PIPE_OFFSET(p) (0x1000 + (p) * FD4VK_VSC_PIPE_SIZE)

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
   uint64_t max_freq; /* Hz, the GPU clock timestamps count */
   uint64_t heap_size;

   struct ir3_compiler *compiler;

   struct vk_sync_type syncobj_type;
   const struct vk_sync_type *sync_types[2];
};

/* Queues of the one family: Android's UI renderer requires two */
#define FD4VK_QUEUE_COUNT 2

struct fd4vk_queue {
   struct vk_queue vk;
   struct fd_pipe *pipe; /* the device's */
   /* Fence of the last submit with work, or -1; submits are in order, so
    * work-less submits signal with it */
   int last_fence_fd;
};

struct fd4vk_device {
   struct vk_device vk;
   struct fd4vk_physical_device *pdev;
   struct fd_device *dev;
   /* One kernel submit queue for all queues, submits serialized by
    * submit_lock */
   struct fd_pipe *pipe;
   simple_mtx_t submit_lock;
   /* Memory allocated for buffer device addresses */
   simple_mtx_t bda_lock;
   struct list_head bda_mems;
   struct fd4vk_queue queues[FD4VK_QUEUE_COUNT];
   uint32_t queue_count;

   /* The driver's command entrypoints, for primaries and replays */
   struct vk_device_dispatch_table cmd_dispatch;

   /* Internal compute pipelines for transfer commands, made on first use */
   simple_mtx_t meta_lock;
   VkDescriptorSetLayout meta_set_layout;
   VkPipelineLayout meta_layout;
   VkPipeline copy_pipeline;
   VkPipeline fill_pipeline;
   VkPipeline qresolve_pipeline;

   /* Shader private memory (VS, FS) and VSC buffers, as fd4_context */
   struct fd_bo *pvt_bo;
   /* Private memory of shaders that spill (ldp/stp), per stage (VS, FS,
    * CS): grown to the largest per-fiber size uploaded so far; replaced
    * buffers stay until the device goes, for recorded command buffers */
   struct fd4vk_pvt {
      struct fd_bo *bo;
      uint32_t per_fiber;
      uint32_t param; /* SP_xS_PVT_MEM_PARAM */
      uint32_t size;  /* SP_CS_PVT_MEM_SIZE */
   } pvt[3];
   simple_mtx_t pvt_lock;
   struct util_dynarray pvt_old; /* struct fd_bo * */
   /* Shader binaries, suballocated from shared mapped blocks */
   struct fd_bo_heap *shader_heap;
   struct fd_bo *vsc_bo;
   /* VSC buffers of binned passes, NULL if their allocation failed */
   struct fd_bo *vsc_pipe_bo;
   bool no_binning;

   /* Internal graphics pipelines for render pass loads and clears */
   VkDescriptorSetLayout gfx_meta_set_layout;
   VkPipelineLayout gfx_meta_layout;
   VkPipeline clear_pipeline;
   VkPipeline restore_pipeline[3]; /* float, uint, sint */
   VkPipeline blit_pipeline[3];
   VkPipeline blit3d_pipeline;     /* float blits from 3D images */
   VkPipeline resolve_pipeline[3]; /* shader resolves: float, uint, sint */
};

struct fd4vk_device_memory {
   struct vk_device_memory vk;
   struct fd_bo *bo;
   void *map;
   /* VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: shaders may reach it through
    * addresses, so every submit references it (fd4vk_device::bda_mems) */
   bool bda;
   struct list_head bda_link;
};

struct fd4vk_buffer {
   struct vk_buffer vk;
   struct fd4vk_device_memory *mem;
   VkDeviceSize offset;
};

struct fd4vk_image {
   struct vk_image vk;
   struct fdl_layout layout; /* of plane 0 */
   struct fd4vk_device_memory *mem;
   uint64_t offset;
   uint64_t size; /* of all planes */

   /* Multi-planar (Y'CbCr) formats: the layouts of planes 1 and 2, and
    * where each plane starts in the image; D32_SFLOAT_S8_UINT keeps its
    * stencil (S8) in plane 1 */
   uint32_t plane_count;
   struct fdl_layout plane_layout[2];
   uint64_t plane_offset[3];
   /* The memory each plane is bound to (all the same unless disjoint) */
   struct fd4vk_device_memory *plane_mem[3];
   uint64_t plane_mem_offset[3];
};

/* The plane of a single-plane aspect */
static inline uint32_t
fd4vk_aspect_plane(VkImageAspectFlags aspect)
{
   return (aspect & VK_IMAGE_ASPECT_PLANE_2_BIT)   ? 2
          : (aspect & VK_IMAGE_ASPECT_PLANE_1_BIT) ? 1
                                                   : 0;
}

/* The plane of an aspect of an image: separate stencil is plane 1 */
static inline uint32_t
fd4vk_image_aspect_plane(const struct fd4vk_image *image, VkImageAspectFlags aspect)
{
   if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT &&
       image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      return 1;
   return fd4vk_aspect_plane(aspect);
}

static inline const struct fdl_layout *
fd4vk_image_plane_layout(const struct fd4vk_image *image, uint32_t plane)
{
   return plane ? &image->plane_layout[plane - 1] : &image->layout;
}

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
   bool astc_srgb;
   struct fd4vk_storage_state storage;
   struct fd_bo *bo; /* of the view's plane */
   uint32_t layout_plane; /* the image plane of offset, bo and tex */

   /* Views with a Y'CbCr conversion sample every plane: the descriptors of
    * planes 1 and 2 (plane 0 is the above) */
   uint32_t plane_count;
   struct {
      uint32_t tex[4];
      uint32_t tex4;
      uint64_t offset;
      struct fd_bo *bo;
   } plane[2];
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
   /* The conversion the shader applies, or NULL */
   const struct vk_ycbcr_conversion_state *ycbcr;
   struct vk_ycbcr_conversion_state ycbcr_state;
   uint8_t border[FD4VK_BORDER_SIZE] __attribute__((aligned(16)));
};

/* One chunk of a command buffer's command stream */
struct fd4vk_cs_chunk {
   struct list_head link;
   struct fd_ringbuffer *ring;
   bool ref; /* another chunk's ring, called again (render pass tiles) */
};

/* What is bound to one bind point */
struct fd4vk_desc_state {
   struct fd4vk_pipeline *pipeline;
   struct fd4vk_descriptor_set *sets[MESA_VK_MAX_DESCRIPTOR_SETS];
   uint32_t dyn_offsets[MESA_VK_MAX_DESCRIPTOR_SETS][64];
};

/* An attachment of the current render pass */
struct fd4vk_attachment {
   struct fd4vk_image_view *view;
   VkAttachmentLoadOp load;
   VkAttachmentStoreOp store;
   VkClearValue clear;
   enum pipe_format format;
   uint32_t cpp;
   uint32_t gmem_base;
   /* resolve target of a multisampled attachment */
   struct fd4vk_image_view *resolve;
};

/* Why a render pass was or wasn't binned */
enum fd4vk_bin_reason {
   FD4VK_BIN_BINNED,
   FD4VK_BIN_NOBIN,
   FD4VK_BIN_MULTIVIEW,
   FD4VK_BIN_MSAA,
   FD4VK_BIN_QUERY,
   FD4VK_BIN_RECT,
   FD4VK_BIN_INDIRECT,
   FD4VK_BIN_VS_WRITES,
   FD4VK_BIN_NO_VARIANT,
   FD4VK_BIN_TOO_MANY_DRAWS,
   FD4VK_BIN_NO_DRAWS,
   FD4VK_BIN_FEW_BINS,
   FD4VK_BIN_AREA_OFFSET,
   FD4VK_BIN_PIPE_LIMITS,
   FD4VK_BIN_OOM,
   FD4VK_BIN_REASON_COUNT,
};

/* A draw initiator of a render pass, made USE_VISIBILITY if it is binned */
struct fd4vk_bin_patch {
   uint32_t *dw;
   uint32_t initiator;
};

/* vkCmdClearAttachments rects on layers past 0 of a layered pass: cleared
 * when that layer's tiles are rendered */
struct fd4vk_layer_clear {
   VkRect2D rect;
   uint32_t first, count; /* layers */
   uint32_t cmask;
   VkClearColorValue colors[FD4VK_MAX_RTS];
   VkImageAspectFlags zs;
   float depth;
   uint32_t stencil;
};

/* Graphics state of a command buffer */
struct fd4vk_gfx_state {
   struct vk_vertex_input_state vi;
   struct vk_sample_locations_state sl;

   struct {
      struct fd_bo *bo;
      uint64_t offset, size;
   } vb[MESA_VK_MAX_VERTEX_BINDINGS];

   struct {
      struct fd_bo *bo;
      uint64_t offset, size;
      uint32_t index_size;
   } ib;

   /* Render pass */
   bool rendering;
   /* Its vkCmdBeginRendering parameters, to split it in two */
   VkRenderingInfo info;
   VkRenderingAttachmentInfo info_color[FD4VK_MAX_RTS], info_depth, info_stencil;
   uint32_t view_mask;
   uint32_t layer_count;
   /* Multiview: the view index of the tile being rendered, in memory, for
    * the pass's draws to load */
   struct fd_bo *view_bo;
   uint32_t view_off;
   struct util_dynarray layer_clears; /* fd4vk_layer_clear */
   VkRect2D area;
   uint32_t color_count;
   struct fd4vk_attachment color[FD4VK_MAX_RTS];
   struct fd4vk_attachment zs;
   /* D32_SFLOAT_S8_UINT: zs is the depth plane, sep the stencil plane in
    * a GMEM buffer of its own; views of the planes */
   struct fd4vk_attachment sep;
   struct fd4vk_image_view zs_plane_view, sep_view;
   bool has_depth, has_stencil;
   uint32_t zs_resolve_comps;
   VkAttachmentLoadOp stencil_load;
   VkAttachmentStoreOp stencil_store;

   /* Command stream of the pass, replayed for every tile */
   struct list_head pass_chunks;
   struct fd_ringbuffer *main_ring;

   /* Binning: the pass's draws for the binning pass, and the draw
    * initiators of the pass to switch to USE_VISIBILITY; bin_ok is
    * cleared by anything the binning stream doesn't reproduce */
   bool bin_ok;
   enum fd4vk_bin_reason bin_reason; /* the first that cleared bin_ok */
   uint32_t bin_draws;
   struct list_head bin_chunks;
   struct fd_ringbuffer *bin_ring;
   struct util_dynarray bin_patches; /* fd4vk_bin_patch */

   /* Occlusion samples of the pass: sample k of tile t is at
    * the tile's base (CP_SCRATCH_REG4) + k * 128 */
   uint32_t sample_count;
   /* A4XX sample count encoding of the pass: 0 1x, 1 2x, 2 4x */
   uint32_t msaa;
   uint32_t occ_count;
   struct {
      struct fd_bo *bo;
      uint32_t offset; /* of the query's result */
      int32_t start, end;
      bool final;
   } occ[16];

   /* The active occlusion query, which may span passes */
   struct {
      struct fd_bo *bo;
      uint32_t offset;
      bool active;
   } active_occ;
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
   bool restored;     /* A4xx default state emitted */
   bool gfx_restored; /* and the graphics defaults */
   struct list_head retired_chunks; /* recorded passes, reached by IB */

   struct fd4vk_desc_state compute, gfx;
   uint32_t push[FD4VK_MAX_PUSH_CONSTANTS / 4];
   struct fd4vk_gfx_state gfx_state;

   /* Where new command stream chunks go: chunks, or the pass's chunks */
   struct list_head *cur_chunks;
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
void fd4vk_gfx_meta_finish(struct fd4vk_device *device);
void fd4vk_cmd_bind_graphics_pipeline(struct fd4vk_cmd_buffer *cmd,
                                      struct fd4vk_pipeline *pipeline);

bool fd4vk_external_memory_props(VkExternalMemoryHandleTypeFlagBits type,
                                 VkExternalMemoryProperties *props);

enum pipe_format fd4vk_ms_format(enum pipe_format f);
bool fd4vk_format_is_packed_422(VkFormat vk_format);
enum pipe_format fd4vk_pipe_format(VkFormat vk_format,
                                   VkImageAspectFlags aspect);
uint64_t fd4vk_image_offset(const struct fd4vk_image *image, uint32_t level,
                            uint32_t layer);
uint64_t fd4vk_image_plane_offset(const struct fd4vk_image *image,
                                  uint32_t plane, uint32_t level,
                                  uint32_t layer);
void fd4vk_image_view_init(struct fd4vk_image_view *view,
                           struct fd4vk_image *image,
                           VkImageViewType view_type, VkFormat vk_format,
                           VkImageAspectFlags aspects, uint32_t base_level,
                           uint32_t levels, uint32_t base_layer,
                           uint32_t layers, const VkComponentMapping *swizzle);

void fd4vk_cmd_occlusion_begin(struct fd4vk_cmd_buffer *cmd, struct fd_bo *bo,
                               uint32_t offset);
void fd4vk_cmd_split_pass(struct fd4vk_cmd_buffer *cmd);
struct nir_builder;
struct nir_intrinsic_instr;
bool fd4vk_lower_image_atomic_load(struct nir_builder *b,
                                   struct nir_intrinsic_instr *intr, void *data);
void fd4vk_cmd_occlusion_end(struct fd4vk_cmd_buffer *cmd, struct fd_bo *bo,
                             uint32_t offset);
void fd4vk_meta_query_resolve(struct fd4vk_cmd_buffer *cmd, struct fd_bo *src,
                              uint64_t src_offset, uint32_t ntiles,
                              uint32_t stride, uint32_t start_off,
                              uint32_t end_off, struct fd_bo *dst,
                              uint64_t dst_offset, bool final);

void fd4vk_cmd_add_ref(struct fd4vk_cmd_buffer *cmd, struct fd_ringbuffer *ring);

void *fd4vk_cmd_upload(struct fd4vk_cmd_buffer *cmd, uint32_t size,
                       uint32_t align, struct fd_bo **bo, uint32_t *offset);

void fd4vk_cmd_buffer_emit_ibs(struct fd4vk_cmd_buffer *cmd,
                               struct fd_ringbuffer *primary);

struct nir_instr;
struct nir_shader;
bool fd4vk_dynamic_gather_offset(const struct nir_instr *instr, const void *data);
void fd4vk_lower_gather_offsets(struct nir_shader *nir);

#endif /* FD4VK_PRIVATE_H */

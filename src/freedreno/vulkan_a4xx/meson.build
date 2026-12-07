# Copyright © 2026 davigamer987
# SPDX-License-Identifier: MIT
#
# Vulkan driver for Adreno 4xx

fd4vk_entrypoints = custom_target(
  'fd4vk_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['fd4vk_entrypoints.h', 'fd4vk_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'fd4vk',
    '--beta', with_vulkan_beta.to_string(),
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

fd4vk_as_freedreno = get_option('freedreno-vk-a4xx')

libvulkan_freedreno_a4xx = shared_library(
  fd4vk_as_freedreno ? 'vulkan_freedreno' : 'vulkan_freedreno_a4xx',
  [files('fd4vk_cmd.c', 'fd4vk_compute.c', 'fd4vk_device.c', 'fd4vk_image.c', 'fd4vk_query.c',
         '../../gallium/drivers/freedreno/a4xx/fd4_format.c'),
   fd4vk_entrypoints, freedreno_xml_header_files],
  include_directories : [inc_include, inc_src, inc_freedreno, inc_gallium,
                         inc_gallium_aux,
                         include_directories('../../gallium/drivers/freedreno')],
  link_with : [libfreedreno_drm, libfreedreno_ir3, libfreedreno_layout],
  dependencies : [
    idep_libfreedreno_common,
    dep_libdrm,
    dep_dl,
    dep_m,
    dep_thread,
    idep_vulkan_util,
    idep_vulkan_runtime,
    idep_nir,
    idep_vulkan_wsi_defines,
    idep_mesautil,
  ],
  c_args : [no_override_init_args],
  gnu_symbol_visibility : 'hidden',
  link_args : [vulkan_icd_link_args, ld_args_bsymbolic, ld_args_gc_sections, ld_args_build_id],
  link_depends : vulkan_icd_link_depends,
  install : fd4vk_as_freedreno,
)

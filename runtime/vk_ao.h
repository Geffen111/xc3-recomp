// XC3's native TSSAO and optional XeGTAO replacement (runtime/vk_ao.c).
#pragma once

#include <stdint.h>
#include <vulkan/vulkan.h>

typedef struct VkExec VkExec;

extern VkImage vk_ao_swap_image;   // P0218's half-res R8 target when lighting should sample our replacement

int vk_ao_need_proj(void);
void vk_ao_set_proj(const float proj[4]);   // a, b (clip depth column), proj_x, proj_y
void vk_ao_pass(VkExec *ex);                // called from vk_exec_pass_begin: captures G-buffer depth + gbuf1
int vk_ao_draw(VkExec *ex, int count);      // 1: draw was skipped or replaced by XeGTAO
void vk_ao_stock_draw(VkExec *ex, int count);   // notes a native AO draw that is being recorded
void vk_ao_stock_end(VkExec *ex);              // after the native AO pass closes, before lighting can read it
void vk_ao_swap(VkDescriptorImageInfo *d);  // points lighting descriptor at our refined AO view
void vk_ao_frame(void);                     // per-present reset
void vk_ao_release(void);                   // shutdown before VkDevice destruction

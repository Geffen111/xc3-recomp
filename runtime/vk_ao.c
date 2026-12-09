// XC3's native TSSAO and the optional XeGTAO replacement (XC3_AO = tssao | xegtao, live).
//
// XC3's stock TSSAO runs 8 quarter-resolution (W/4 x H/4) passes (P0192..P0197, P0216..P0217) followed by a single
// half-resolution (W/2 x H/2) R8_UNORM upsample (P0218) sampled by deferred lighting (P0219/P0221) with linear UV
// coordinates. TSSAO can adjust that mask at half resolution or reconstruct it at full resolution along depth edges.
// With XeGTAO:
//   - The G-buffer pass (6 colour targets + D32FS8 scene depth >= 320 px wide) provides full-res scene depth, G-buffer
//     target 1 (material/toon exclusion mask in .a), and the camera projection matrix from vs ubo c3.
//   - The 8 quarter-res TSSAO intermediate passes are skipped.
//   - At the half-res R8_UNORM upsample pass, we dispatch a 3-pass Vulkan compute XeGTAO pipeline:
//       1. gtao_prefilter.comp: linearize scene depth into a 4-mip R32F pyramid (closest-biased weighted filter).
//       2. gtao_main.comp: horizon-based GTAO using the depth pyramid and XC3's exact G-buffer material mask.
//       3. gtao_denoise.comp (x2): separable H + V depth-aware bilateral denoise into RGBA8_UNORM.
//   - Low runs at half render-res (W/2 x H/2). Higher quality tiers sample at scene resolution. Strength is applied
//     to the final visibility after denoising, independently of the sample counts.
#include "vk_ao.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "gtao_denoise_spv.h"
#include "gtao_main_spv.h"
#include "gtao_prefilter_spv.h"
#include "host.h"
#include "platform/platform.h"
#include "tssao_refine_spv.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_rec.h"

#define SCENE_MIN_W 320u
#define DEPTH_MIPS 4

enum { MODE_TSSAO, MODE_XEGTAO };
enum { QUALITY_LOW, QUALITY_MEDIUM, QUALITY_HIGH, QUALITY_ULTRA };
static const char *const QUALITY_NAME[] = {"low", "medium", "high", "ultra"};

typedef struct {
    int slices;       // GTAO slice count
    int steps;        // steps per direction per slice
    int full_res;     // 0: W/2 x H/2, 1: W x H (full render-res + descriptor swap)
} Quality;

static const Quality QUALITIES[] = {
    {2, 4, 0}, {3, 4, 1}, {4, 5, 1}, {6, 6, 1},
};

#define GTAO_RADIUS 0.95f
#define GTAO_POWER 1.65f
#define GTAO_MAX_PX 64.0f
#define GTAO_FLOOR 0.10f
#define FADE_START 450.0f
#define FADE_END 950.0f
#define FAR_CLIP 25000.0f
#define DENOISE_SHARP 48.0f

enum { IMG_A, IMG_B, IMG_F, NIMG };

VkImage vk_ao_swap_image;

static struct {
    int tried, ok, stock_tried;
    int configured, mode, quality, stock_full, strength;
    unsigned cfg_ver;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkFormat work_fmt;   // RG16F, or RGBA16F when RG16F lacks STORAGE_IMAGE_BIT
    VkDescriptorSetLayout dsl_pre, dsl_ao;
    VkPipelineLayout lay_pre, lay_ao;
    VkPipeline p_pre, p_main, p_denoise, p_stock;
    VkSampler near_mip;  // nearest, mipmap nearest, maxLod = DEPTH_MIPS - 1

    // Depth pyramid (scene size sw x sh, DEPTH_MIPS levels, R32F)
    uint32_t sw, sh;
    VkImage dmip;
    VmaAllocation dmip_mem;
    VkImageView dmip_all;
    VkImageView dmip_lvl[DEPTH_MIPS];

    // Work + output images (ow x oh)
    uint32_t ow, oh;
    VkImage img[NIMG];
    VmaAllocation mem[NIMG];
    VkImageView view[NIMG];
    VkImage stock_img;
    VkImageView stock_view;
    VmaAllocation stock_mem;
    uint32_t stock_w, stock_h;
    VkImageView swap_view;

    // Per-frame captured state
    int gbuf, has_proj, ran, stock_quarter;
    VkImage stock_pending;
    VkExecTarget depth, gbuf1;
    float proj[4];   // a, b, proj_x, proj_y
    uint64_t frames, stock_frames;
} K;

static int ao_active(void) {
    unsigned v = cfg_version();
    // Keep the method and parameters fixed once the frame has a G-buffer.
    if (!K.gbuf && (!K.configured || v != K.cfg_ver)) {
        int xe = !strcmp(cfg_value("XC3_AO"), "xegtao");
        const char *q = cfg_value("XC3_AO_XEGTAO_QUALITY");
        int quality = !strcmp(q, "low") ? QUALITY_LOW : !strcmp(q, "high") ? QUALITY_HIGH
                    : !strcmp(q, "ultra") ? QUALITY_ULTRA : QUALITY_MEDIUM;
        int full = !strcmp(cfg_value("XC3_AO_TSSAO_QUALITY"), "full");
        int strength = cfg_int(xe ? "XC3_AO_XEGTAO_STRENGTH" : "XC3_AO_TSSAO_STRENGTH");
        strength = strength < 0 ? 0 : strength > 200 ? 200 : strength;
        if (!K.configured || K.mode != xe || K.quality != quality || K.stock_full != full || K.strength != strength) {
            rt_log("vk: ambient occlusion: %s (%s, strength %d%%)", xe ? "XeGTAO" : "TSSAO",
                   xe ? QUALITY_NAME[quality] : full ? "full-resolution reconstruction" : "original", strength);
            K.frames = K.stock_frames = 0;
        }
        K.configured = 1;
        K.cfg_ver = v;
        K.mode = xe ? MODE_XEGTAO : MODE_TSSAO;
        K.quality = quality;
        K.stock_full = full;
        K.strength = strength;
    }
    return K.mode == MODE_XEGTAO || K.stock_full || K.strength != 100;
}

int vk_ao_need_proj(void) { return K.gbuf && !K.has_proj && (K.mode == MODE_XEGTAO || K.stock_full); }

void vk_ao_set_proj(const float proj[4]) {
    memcpy(K.proj, proj, sizeof K.proj);
    K.has_proj = 1;
}

static VkPipeline make_pipe(VkCtx *c, VkPipelineLayout lay, const uint32_t *words, size_t bytes) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = words};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
        .layout = lay};
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &p);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS ? p : VK_NULL_HANDLE;
}

static int init(void) {
    if (K.tried) return K.ok;
    K.tried = 1;
    VkCtx *c = vk_ctx();
    if (!c) return 0;
    K.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!K.push) return 0;

    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R16G16_SFLOAT, &fp);
    K.work_fmt = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ? VK_FORMAT_R16G16_SFLOAT
                                                                                  : VK_FORMAT_R16G16B16A16_SFLOAT;

    // Prefilter layout: binding 0 = sampler, binding 1 = storage image; 48B push constants
    VkDescriptorSetLayoutBinding bp[2] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo dcp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = bp};
    VkPushConstantRange prp = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
    VkPipelineLayoutCreateInfo lcp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &K.dsl_pre, .pushConstantRangeCount = 1, .pPushConstantRanges = &prp};

    // Main + denoise layout: 0=sampler, 1=sampler, 2=storage, 3=sampler, 4=storage; 64B push constants
    VkDescriptorSetLayoutBinding ba[5] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo dca = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 5, .pBindings = ba};
    VkPushConstantRange pra = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo lca = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &K.dsl_ao, .pushConstantRangeCount = 1, .pPushConstantRanges = &pra};

    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                              .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
                              .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .maxLod = (float)(DEPTH_MIPS - 1)};

    if (vkCreateDescriptorSetLayout(c->device, &dcp, NULL, &K.dsl_pre) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &lcp, NULL, &K.lay_pre) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(c->device, &dca, NULL, &K.dsl_ao) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &lca, NULL, &K.lay_ao) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &K.near_mip) != VK_SUCCESS)
        goto fail;

    K.p_pre = make_pipe(c, K.lay_pre, gtao_prefilter_spv, sizeof gtao_prefilter_spv);
    K.p_main = make_pipe(c, K.lay_ao, gtao_main_spv, sizeof gtao_main_spv);
    K.p_denoise = make_pipe(c, K.lay_ao, gtao_denoise_spv, sizeof gtao_denoise_spv);
    if (!K.p_pre || !K.p_main || !K.p_denoise) goto fail;
    return K.ok = 1;

fail:
    rt_log("vk: ambient occlusion: XeGTAO compute setup failed; keeping game TSSAO");
    vk_ao_release();
    K.tried = 1;
    return 0;
}

static void dmip_free(int immediate) {
    VkCtx *c = vk_ctx();
    if (K.dmip_all) {
        if (immediate && c) vkDestroyImageView(c->device, K.dmip_all, NULL);
        else vk_defer_view(K.dmip_all);
        K.dmip_all = VK_NULL_HANDLE;
    }
    for (int i = 0; i < DEPTH_MIPS; i++)
        if (K.dmip_lvl[i]) {
            if (immediate && c) vkDestroyImageView(c->device, K.dmip_lvl[i], NULL);
            else vk_defer_view(K.dmip_lvl[i]);
            K.dmip_lvl[i] = VK_NULL_HANDLE;
        }
    if (K.dmip) {
        if (immediate && c) vmaDestroyImage(c->vma, K.dmip, K.dmip_mem);
        else vk_defer_image(K.dmip, K.dmip_mem);
        K.dmip = VK_NULL_HANDLE;
        K.dmip_mem = NULL;
    }
    K.sw = K.sh = 0;
}

static void work_free(int immediate) {
    VkCtx *c = vk_ctx();
    for (int i = 0; i < NIMG; i++) {
        if (K.view[i]) {
            if (immediate && c) vkDestroyImageView(c->device, K.view[i], NULL);
            else vk_defer_view(K.view[i]);
            K.view[i] = VK_NULL_HANDLE;
        }
        if (K.img[i]) {
            if (immediate && c) vmaDestroyImage(c->vma, K.img[i], K.mem[i]);
            else vk_defer_image(K.img[i], K.mem[i]);
            K.img[i] = VK_NULL_HANDLE;
            K.mem[i] = NULL;
        }
    }
    K.ow = K.oh = 0;
}

static int ensure_images(VkCommandBuffer cb, uint32_t sw, uint32_t sh, uint32_t ow, uint32_t oh) {
    VkCtx *c = vk_ctx();
    if (K.sw != sw || K.sh != sh || !K.dmip) {
        if (K.dmip) dmip_free(0);
        VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .format = VK_FORMAT_R32_SFLOAT, .extent = {sw, sh, 1}, .mipLevels = DEPTH_MIPS,
                                .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        if (vmaCreateImage(c->vma, &ii, &ai, &K.dmip, &K.dmip_mem, NULL) != VK_SUCCESS) goto fail;
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = K.dmip,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_SFLOAT,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, DEPTH_MIPS, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &K.dmip_all) != VK_SUCCESS) goto fail;
        for (uint32_t i = 0; i < DEPTH_MIPS; i++) {
            vi.subresourceRange.baseMipLevel = i;
            vi.subresourceRange.levelCount = 1;
            if (vkCreateImageView(c->device, &vi, NULL, &K.dmip_lvl[i]) != VK_SUCCESS) goto fail;
        }
        VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                    .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                    .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = K.dmip,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, DEPTH_MIPS, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                               .pImageMemoryBarriers = &ib};
        vkCmdPipelineBarrier2(cb, &di);
        K.sw = sw, K.sh = sh;
    }
    if (K.ow != ow || K.oh != oh || !K.img[0]) {
        if (K.img[0]) work_free(0);
        VkImageMemoryBarrier2 ib[NIMG];
        for (int i = 0; i < NIMG; i++) {
            VkFormat f = i == IMG_F ? VK_FORMAT_R8G8B8A8_UNORM : K.work_fmt;
            VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                    .format = f, .extent = {ow, oh, 1}, .mipLevels = 1, .arrayLayers = 1,
                                    .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                    .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
            if (vmaCreateImage(c->vma, &ii, &ai, &K.img[i], &K.mem[i], NULL) != VK_SUCCESS) goto fail;
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = K.img[i],
                                        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (vkCreateImageView(c->device, &vi, NULL, &K.view[i]) != VK_SUCCESS) goto fail;
            ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = K.img[i],
                                            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = NIMG,
                               .pImageMemoryBarriers = ib};
        vkCmdPipelineBarrier2(cb, &di);
        K.ow = ow, K.oh = oh;
    }
    return 1;
fail:
    dmip_free(0);
    work_free(0);
    return 0;
}

static void cs_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                            VK_ACCESS_2_TRANSFER_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

static void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

static int run_gtao(VkExec *ex, const VkExecTarget *t) {
    VkCommandBuffer cb = ex->cb;
    const VkExecTarget *z = &K.depth, *g1 = &K.gbuf1;
    const Quality *q = &QUALITIES[K.quality];
    uint32_t sw = z->width, sh = z->height;
    uint32_t ow = q->full_res ? sw : t->width, oh = q->full_res ? sh : t->height;

    vk_exec_barrier(ex);
    if (!ensure_images(cb, sw, sh, ow, oh)) return 0;

    VkImageView zv = vk_exec_target_view(z->img, z->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT,
                                         z->level, z->base_layer, 1, 0);
    VkImageView gv = vk_exec_target_view(g1->img, g1->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         g1->level, g1->base_layer, 1, 0);
    if (!zv || !gv) return 0;

    // 1. Depth prefilter pyramid (mip 0 linearize + mips 1..3 weighted downsample)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.p_pre);
    uint32_t mw = sw, mh = sh;
    for (int i = 0; i < DEPTH_MIPS; i++) {
        uint32_t nw = i ? (mw > 1 ? mw >> 1 : 1) : sw;
        uint32_t nh = i ? (mh > 1 ? mh >> 1 : 1) : sh;
        VkDescriptorImageInfo ii[2] = {
            {K.near_mip, i ? K.dmip_lvl[i - 1] : zv, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, K.dmip_lvl[i], VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet wr[2] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii[0]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii[1]},
        };
        struct { float proj[4]; int32_t dst[2], src[2], pass_idx; float far_clip, p0, p1; } pcp = {
            {K.proj[0], K.proj[1], K.proj[2], K.proj[3]},
            {(int32_t)nw, (int32_t)nh}, {(int32_t)mw, (int32_t)mh}, i, FAR_CLIP, 0, 0};
        rec_push(K.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.lay_pre, 0, 2, wr);
        vkCmdPushConstants(cb, K.lay_pre, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcp, &pcp);
        vkCmdDispatch(cb, (nw + 7) / 8, (nh + 7) / 8, 1);
        cs_barrier(cb);
        mw = nw, mh = nh;
    }

    // 2. XeGTAO main pass
    {
        VkDescriptorImageInfo ii[5] = {
            {K.near_mip, K.dmip_all, VK_IMAGE_LAYOUT_GENERAL},
            {K.near_mip, gv, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, K.view[IMG_A], VK_IMAGE_LAYOUT_GENERAL},
            {K.near_mip, K.view[IMG_B], VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, K.view[IMG_F], VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet wr[5];
        for (uint32_t i = 0; i < 5; i++) {
            int st = (i == 2 || i == 4);
            wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = st ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           .pImageInfo = &ii[i]};
        }
        struct {
            float proj[4], look[4], out_size[2], src_size[2], max_px, lo;
            int32_t slices, steps;
        } pcm = {
            {K.proj[0], K.proj[1], K.proj[2], K.proj[3]},
            {GTAO_RADIUS, GTAO_POWER, FADE_START, FADE_END},
            {(float)ow, (float)oh}, {(float)sw, (float)sh},
            GTAO_MAX_PX * ((float)sh / 1080.0f), GTAO_FLOOR, q->slices, q->steps};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.p_main);
        rec_push(K.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.lay_ao, 0, 5, wr);
        vkCmdPushConstants(cb, K.lay_ao, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcm, &pcm);
        vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
        cs_barrier(cb);
    }

    // 3. Separable depth-aware bilateral denoise (H: IMG_A -> IMG_B, V: IMG_B -> IMG_F)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.p_denoise);
    for (int pass = 0; pass < 2; pass++) {
        VkDescriptorImageInfo ii[5] = {
            {K.near_mip, K.dmip_all, VK_IMAGE_LAYOUT_GENERAL},
            {K.near_mip, gv, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, K.view[pass ? IMG_A : IMG_B], VK_IMAGE_LAYOUT_GENERAL},
            {K.near_mip, K.view[pass ? IMG_B : IMG_A], VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, K.view[IMG_F], VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet wr[5];
        for (uint32_t i = 0; i < 5; i++) {
            int st = (i == 2 || i == 4);
            wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = st ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           .pImageInfo = &ii[i]};
        }
        float pcd[8] = {(float)ow, (float)oh, pass ? 0.0f : 1.0f, pass ? 1.0f : 0.0f,
                        pass ? 1.0f : 0.0f, DENOISE_SHARP, K.strength / 100.0f, 0.0f};
        rec_push(K.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.lay_ao, 0, 5, wr);
        vkCmdPushConstants(cb, K.lay_ao, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcd, pcd);
        vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
        cs_barrier(cb);
    }

    // Blit into XC3's half-res R8 AO target (and swap lighting descriptors to full-res view when full_res == 1).
    VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .srcOffsets = {{0, 0, 0}, {(int32_t)ow, (int32_t)oh, 1}},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1},
                      .dstOffsets = {{0, 0, 0}, {(int32_t)t->width, (int32_t)t->height, 1}}};
    vkCmdBlitImage(cb, K.img[IMG_F], VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl,
                   ow == t->width ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    full_barrier(cb);
    vk_texture_gpu_written(t->tex);
    if (q->full_res) {
        vk_ao_swap_image = t->image;
        K.swap_view = K.view[IMG_F];
    }

    ex->recorded += 28;
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_draw_new_cb();

    if (++K.frames == 1 || K.frames % 3600 == 0)
        rt_log("vk: XeGTAO: %llu frames (%s, %ux%u, scene %ux%u, proj %.5f %.5f %.3f %.3f)",
               (unsigned long long)K.frames, QUALITY_NAME[K.quality], ow, oh, sw, sh,
               K.proj[0], K.proj[1], K.proj[2], K.proj[3]);
    return 1;
}

void vk_ao_pass(VkExec *ex) {
    if (!ao_active()) return;
    const VkExecTarget *z = &ex->depth;
    if (ex->pass_ncolor >= 5 && z->image && z->img && z->format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
        z->width >= SCENE_MIN_W && z->samples <= 1 && ex->color[1].image && ex->color[1].img &&
        ex->color[1].width == z->width && ex->color[1].height == z->height) {
        K.depth = *z;
        K.gbuf1 = ex->color[1];
        K.gbuf = 1;
    }
}

// ---- XC3_GPU_PASSES=1: GPU time for XeGTAO
#define AO_PT_SLOTS 128
static struct {
    int on;
    VkQueryPool pool;
    uint32_t next;
    double period;
    PlatMutex lock;
    uint64_t ns, frames;
} AO_PROF = {.on = -1, .lock = PLAT_MUTEX_INIT};

static int ao_pt_on(VkCtx *c) {
    if (AO_PROF.on >= 0) return AO_PROF.on;
    const char *e = cfg_get("XC3_GPU_PASSES");
    AO_PROF.on = 0;
    if (!e || *e != '1') return 0;
    VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                .queryCount = AO_PT_SLOTS * 2};
    if (vkCreateQueryPool(c->device, &qi, NULL, &AO_PROF.pool) != VK_SUCCESS) return 0;
    AO_PROF.period = c->props.limits.timestampPeriod;
    AO_PROF.on = 1;
    return 1;
}

static void ao_pt_cb(void *arg) {
    uint32_t base = (uint32_t)(uintptr_t)arg;
    VkCtx *c = vk_ctx();
    uint64_t t[2] = {0};
    if (AO_PROF.pool && vkGetQueryPoolResults(c->device, AO_PROF.pool, base, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        plat_mutex_lock(&AO_PROF.lock);
        if (t[1] >= t[0]) AO_PROF.ns += (uint64_t)((double)(t[1] - t[0]) * AO_PROF.period);
        if (++AO_PROF.frames >= 120) {
            rt_log("gpu ao: %llu frames: XeGTAO %.3f ms", (unsigned long long)AO_PROF.frames,
                   AO_PROF.ns / 1e6 / (double)AO_PROF.frames);
            AO_PROF.ns = AO_PROF.frames = 0;
        }
        plat_mutex_unlock(&AO_PROF.lock);
    }
}

static int quarter_ao(const VkExec *ex) {
    if (ex->pass_w != K.depth.width / 4 || ex->pass_h != K.depth.height / 4) return 0;
    const VkExecTarget *t = &ex->color[0];
    if (ex->pass_ncolor == 0) return ex->depth.image && ex->depth.format == VK_FORMAT_D16_UNORM;
    if (ex->pass_ncolor == 1)
        return t->image && (t->format == VK_FORMAT_R8_UNORM || t->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    return ex->pass_ncolor == 2 && t->image && ex->color[1].image &&
           t->format == VK_FORMAT_R8_UNORM && ex->color[1].format == VK_FORMAT_R8_UNORM;
}

static int half_ao(const VkExec *ex) {
    const VkExecTarget *t = &ex->color[0];
    return ex->pass_ncolor == 1 && !ex->depth.image && t->image && t->img &&
           t->format == VK_FORMAT_R8_UNORM && t->width == K.depth.width / 2 && t->height == K.depth.height / 2 &&
           !t->is3d && t->layers == 1 && t->samples <= 1;
}

int vk_ao_draw(VkExec *ex, int count) {
    if (!K.gbuf || K.mode != MODE_XEGTAO || K.ran || count > 6) return 0;
    if (!K.has_proj) {
        if (half_ao(ex)) {
            static int warned;
            if (!warned++) rt_log("vk: XeGTAO: skipped AO pass (camera projection not captured from G-buffer c3)");
        }
        return 0;
    }

    // Skip XC3's 8 quarter-res TSSAO intermediate passes (P0192..P0197, P0216..P0217)
    if (quarter_ao(ex)) return !K.tried || K.ok;

    // Intercept P0218: final half-res R8_UNORM AO upsample (single R8 color target, no depth target)
    if (half_ao(ex)) {
        if (!init()) return 0;
        int was_in_pass = ex->in_pass;
        if (was_in_pass) vk_exec_pass_end(ex);
        int prof = ao_pt_on(vk_ctx()) && ex->fence;
        uint32_t pt_base = 0;
        if (prof) {
            pt_base = (AO_PROF.next++ % AO_PT_SLOTS) * 2;
            vkCmdResetQueryPool(ex->cb, AO_PROF.pool, pt_base, 2);
            vkCmdWriteTimestamp(ex->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, AO_PROF.pool, pt_base);
        }
        K.ran = run_gtao(ex, &ex->color[0]);
        if (prof && K.ran) {
            vkCmdWriteTimestamp(ex->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, AO_PROF.pool, pt_base + 1);
            vk_completion_add(ex->fence, ao_pt_cb, (void *)(uintptr_t)pt_base);
        }
        if (!K.ran && was_in_pass) {
            ex->dirty |= VK_EXEC_DIRTY_VIEWPORT | VK_EXEC_DIRTY_SCISSOR;
            vk_exec_pass_begin(ex);
        }
        return K.ran;
    }
    return 0;
}

static void stock_free(int immediate) {
    VkCtx *c = vk_ctx();
    if (K.stock_view) {
        if (immediate) vkDestroyImageView(c->device, K.stock_view, NULL);
        else vk_defer_view(K.stock_view);
    }
    if (K.stock_img) {
        if (immediate) vmaDestroyImage(c->vma, K.stock_img, K.stock_mem);
        else vk_defer_image(K.stock_img, K.stock_mem);
    }
    K.stock_view = VK_NULL_HANDLE;
    K.stock_img = VK_NULL_HANDLE;
    K.stock_mem = NULL;
    K.stock_w = K.stock_h = 0;
}

static int ensure_stock_image(VkCommandBuffer cb, uint32_t w, uint32_t h) {
    if (K.stock_view && K.stock_w == w && K.stock_h == h) return 1;
    stock_free(0);
    VkCtx *c = vk_ctx();
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {w, h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &K.stock_img, &K.stock_mem, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = K.stock_img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ci.format,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &K.stock_view) != VK_SUCCESS) {
        stock_free(0);
        return 0;
    }
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                               .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                               .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = K.stock_img, .subresourceRange = vi.subresourceRange};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &di);
    K.stock_w = w, K.stock_h = h;
    return 1;
}

void vk_ao_stock_draw(VkExec *ex, int count) {
    if (!K.gbuf || K.mode != MODE_TSSAO || K.ran || count > 6) return;
    if (quarter_ao(ex)) K.stock_quarter = 1;
    if (K.stock_quarter && half_ao(ex) && !(ex->fbl_mask & 1)) K.stock_pending = ex->color[0].image;
}

void vk_ao_stock_end(VkExec *ex) {
    if (!K.stock_pending || K.stock_pending != ex->color[0].image) return;
    K.stock_pending = VK_NULL_HANDLE;
    K.ran = 1;
    int full = K.stock_full && K.has_proj;
    if ((!full && K.strength == 100) || !init()) return;
    if (!K.stock_tried) {
        K.stock_tried = 1;
        K.p_stock = make_pipe(vk_ctx(), K.lay_ao, tssao_refine_spv, sizeof tssao_refine_spv);
        if (!K.p_stock) rt_log("vk: TSSAO refinement pipeline unavailable; using the game's AO");
    }
    if (!K.p_stock) return;
    const VkExecTarget *t = &ex->color[0], *z = &K.depth, *g = &K.gbuf1;
    uint32_t w = full ? z->width : t->width, h = full ? z->height : t->height;
    VkImageView av = vk_exec_target_view(t->img, t->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                        t->level, t->base_layer, 1, 0);
    VkImageView zv = full ? vk_exec_target_view(z->img, z->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT,
                                               z->level, z->base_layer, 1, 0) : av;
    VkImageView gv = full ? vk_exec_target_view(g->img, g->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                               g->level, g->base_layer, 1, 0) : av;
    VkCommandBuffer cb = ex->cb;
    if (!av || !zv || !gv || !ensure_stock_image(cb, w, h)) return;

    // P0218's color writes and the G-buffer depth are both visible before sampling outside the rendering pass.
    full_barrier(cb);
    VkDescriptorImageInfo ii[] = {
        {K.near_mip, av, VK_IMAGE_LAYOUT_GENERAL}, {K.near_mip, zv, VK_IMAGE_LAYOUT_GENERAL},
        {K.near_mip, gv, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, K.stock_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    static const uint32_t slots[] = {0, 1, 3, 4};
    VkWriteDescriptorSet wr[4];
    for (uint32_t i = 0; i < 4; i++) {
        wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = slots[i],
                                       .descriptorCount = 1, .pImageInfo = &ii[i],
                                       .descriptorType = i == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    }
    struct { float proj[2], strength; int32_t full; } pc = {{K.proj[0], K.proj[1]}, K.strength / 100.0f, full};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.p_stock);
    rec_push(K.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.lay_ao, 0, 4, wr);
    vkCmdPushConstants(cb, K.lay_ao, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    full_barrier(cb);
    ex->recorded += 5;
    vk_exec_draw_new_cb();
    vk_ao_swap_image = t->image;
    K.swap_view = K.stock_view;
    if (++K.stock_frames == 1 || K.stock_frames % 3600 == 0)
        rt_log("vk: TSSAO: %llu adjusted frames (%ux%u from %ux%u, strength %d%%)",
               (unsigned long long)K.stock_frames, w, h, t->width, t->height, K.strength);
}

void vk_ao_swap(VkDescriptorImageInfo *d) {
    if (K.swap_view) d->imageView = K.swap_view, d->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
}

void vk_ao_frame(void) {
    K.gbuf = K.has_proj = K.ran = K.stock_quarter = 0;
    K.stock_pending = VK_NULL_HANDLE;
    K.swap_view = VK_NULL_HANDLE;
    vk_ao_swap_image = VK_NULL_HANDLE;
}

void vk_ao_release(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (AO_PROF.pool) vkDestroyQueryPool(c->device, AO_PROF.pool, NULL), AO_PROF.pool = VK_NULL_HANDLE, AO_PROF.on = -1;
    dmip_free(1);
    work_free(1);
    stock_free(1);
    if (K.p_pre) vkDestroyPipeline(c->device, K.p_pre, NULL);
    if (K.p_main) vkDestroyPipeline(c->device, K.p_main, NULL);
    if (K.p_denoise) vkDestroyPipeline(c->device, K.p_denoise, NULL);
    if (K.p_stock) vkDestroyPipeline(c->device, K.p_stock, NULL);
    if (K.near_mip) vkDestroySampler(c->device, K.near_mip, NULL);
    if (K.lay_pre) vkDestroyPipelineLayout(c->device, K.lay_pre, NULL);
    if (K.lay_ao) vkDestroyPipelineLayout(c->device, K.lay_ao, NULL);
    if (K.dsl_pre) vkDestroyDescriptorSetLayout(c->device, K.dsl_pre, NULL);
    if (K.dsl_ao) vkDestroyDescriptorSetLayout(c->device, K.dsl_ao, NULL);
    memset(&K, 0, sizeof K);
    vk_ao_swap_image = VK_NULL_HANDLE;
}

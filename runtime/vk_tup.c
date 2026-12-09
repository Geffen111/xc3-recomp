// Temporal upscaling in place of the game's own: XC3_UPSCALER=fsr3 runs AMD FidelityFX Super Resolution 3.1;
// dlss runs NVIDIA DLSS (vk_sl.cpp), where the game reconstructs its scene.
//
// The game draws the scene and its post effects at half the game resolution (960x544 at 1920x1080; with the patch set
// "scene", resolution.c, at the render scale instead), tonemaps it, and brings it to the game resolution with a 2x2
// temporal reconstruction of its own: five full-screen draws (fragment shaders 8a739994fe8f27fd, 3860d1fb663cc4c7,
// c7ccb6fe83468b61, f1c308ed7843326d and 9a7f297f8b22180b, named by the FNV-1a hash of their SPIR-V as vk_dump.c prints
// it) that read the tonemapped colour, the depth, the previous depth, the motion vector target and the previous output,
// and write the output, which a copy (fragment shader de3f095d826afe46) then brings into the frame the interface is drawn
// over. The camera alternates a quarter-pixel jitter each frame: the projection's [0][2] and [1][2] in the camera block
// (c3 rows 3 and 4) are -+1/(2 w) and +-1/(2 h) of the render size w x h, and the first draw's block c4 holds the phase
// at [2].z (0: -1/(2 w), +1/(2 h)), the render size at [0].xy and the output size at [1].xy.
//
// vk_exec_draw.c prepare_draw hands each fragment shader to vk_tup_role. The first draw's textures (slot 0 colour,
// slot 2 motion, slot 3 depth) and constants are captured and the five draws are skipped; at the last one the replay
// records vk_tup_record in their place: a compute pass (shaders/tup_prep.comp) copies the colour and the depth into
// images of ours and decodes the motion vectors, FSR or DLSS runs on those, and its result is copied into the output
// target. A frame whose first draw cannot be captured keeps the game's reconstruction.
//
// With the scaled scene (render_scale, and upscaler = dlaa at the full size) the reconstruction writes twice the scene
// size and the game's copy halves that into a target of the scene size, which nothing brings into the frame. There
// the upscaler writes the frame size into an image of its own, and vk_exec_draw.c tup_fixup stretches it (or, without
// a temporal upscaler, the copy's target) into the frame before the interface is drawn: DLAA renders at 1:1, and
// render_scale 67 is DLSS's quality mode.
//
// FSR comes from AMD's signed amd_fidelityfx_vk.dll (FidelityFX SDK 1.1.4) next to xc3.exe, loaded on first use; the
// API headers in third_party/ffx_api are AMD's, unmodified (MIT), but for the Vulkan one, declared below. The DLL
// records its dispatches straight into the command buffer, so the recorder thread (vk_rec.h) is drained first: the
// calls stay in order. DLSS does the same through Streamline.
#include "vk.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#include "cfg.h"
#include "dispatch.h"
#include "host.h"
#include "platform/platform.h"
// ffx_api.h marks its entry points __declspec(dllexport) on every target; only the function pointer types are used
// here (the DLL is loaded at run time), so elsewhere the attribute is dropped for the include.
#ifndef _WIN32
#define __declspec(x)
#endif
#include "third_party/ffx_api/ffx_api.h"
#include "third_party/ffx_api/ffx_upscale.h"
#ifndef _WIN32
#undef __declspec
#endif
#include "cmaa2_apply_spv.h"
#include "cmaa2_edges_spv.h"
#include "cmaa2_process_spv.h"
#include "tup_cut_bloom_spv.h"
#include "tup_cut_dof_spv.h"
#include "tup_dither_spv.h"
#include "tup_prep8_spv.h"
#include "tup_prep_spv.h"
#include "tup_taa_meta_spv.h"
#include "tup_tonemap_spv.h"
#include "vk_exec.h"
#include "vk_fg.h"
#include "vk_rec.h"
#include "vk_sl.h"

#define SLOTS 8

// The Vulkan back-end description of ffx_api/vk/ffx_api_vk.h (FidelityFX SDK 1.1.4), which C cannot include: it names
// its structures without the struct tag. Same layout and type value; SDK 2.x (optional libffx_vk_linux.so) uses 0x01000003.
#define FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK    0x0000003u
#define FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_V2 0x01000003u
struct ffxCreateBackendVKDesc {
    ffxCreateContextDescHeader header;
    VkDevice vkDevice;
    VkPhysicalDevice vkPhysicalDevice;
    PFN_vkGetDeviceProcAddr vkDeviceProcAddr;
};

static const uint64_t ROLE_HASH[VK_TUP_ROLES] = {0, 0x8a739994fe8f27fdull, 0x3860d1fb663cc4c7ull,
                                                 0xc7ccb6fe83468b61ull, 0xf1c308ed7843326dull, 0x9a7f297f8b22180bull,
                                                 0xde3f095d826afe46ull};
// The same draws translated with the gather coordinate bias (vk_caps.c vk_caps_init, gfx_shader_set_host): the first
// four sample with textureGather, and the biased translation hashes differently; the last draw and the copy do not.
// Measured on an RX 9070 XT with RADV (Mesa 26.2.6), which master biases; with the bias off the table above matches.
// The bias bits are subTexelPrecisionBits (8 there), so other GPUs that get the bias should hash as here. These hashes
// hold for an 8-bit bias only: another subTexelPrecisionBits, or an XC3_GATHER_BIAS override, translates the first four
// draws differently again, and they are not found (XC3_TUP_DEBUG=1 logs the hashes to put here).
static const uint64_t ROLE_HASH_BIASED[VK_TUP_ROLES] = {0, 0xd98b31593b0eedbbull, 0xe678f501d0ad2b98ull,
                                                        0xa03582083a014747ull, 0xea16faa2707721feull, 0x9a7f297f8b22180bull,
                                                        0xde3f095d826afe46ull};
// Intel Iris Xe / Mesa ANV (softfloat64=true, gather_bias=8) SPIR-V FNV-1a hashes of the same 5 reconstruction draws
// and the play-mode copy draw:
static const uint64_t ROLE_HASH_INTEL[VK_TUP_ROLES] = {0, 0x0bc2be246e4f3612ull, 0x5fb7f01c0ecd7bd5ull,
                                                       0x7e96ae8e4198260eull, 0xf31f2f13732e0df3ull, 0x64db55ab66819f7eull,
                                                       0x66e6333e84f22b17ull};

typedef struct {
    VkImage image;
    VmaAllocation alloc;
    VkImageView view;
} Img;

typedef struct {
    VkBuffer buf;
    VmaAllocation alloc;
    VkDeviceSize size;
} Buf;

// Frame generation's picture without the interface: the upscaler's output is the frame before the game draws its
// interface over it, so a copy of it per frame id (HL_RING of them, so the present of frame id reads its own while
// later frames are recorded) is what the generators compare the back buffer with to keep the HUD out of the frames
// they make (vk_tup_hudless; gfx_present.c scales it as it scales the picture).
#define HL_RING 4

static struct {
    Img img[HL_RING];
    uint64_t id[HL_RING];   // frame id + 1 whose picture img holds
    uint32_t w, h;
} HL;

static struct {
    int tried, ok;                      // ok: the input pass exists
    int ffx_tried;                      // FidelityFX library looked for (lib: found)
    int ffx_v2;                         // 1: libffx_vk_linux.so (FidelityFX SDK 2.x backend desc type)
    int mode, logged_mode;              // VK_TUP_* of the frame before; the last one logged
    void *lib;
    PfnFfxCreateContext create;
    PfnFfxDestroyContext destroy;
    PfnFfxDispatch dispatch;
    PfnFfxQuery query;
    ffxContext ctx, hdr_ctx;
    uint32_t rw, rh, ow, oh;            // our images' sizes: the largest render size seen, the output size
    uint32_t crw, crh, cow, coh;        // the SDR FSR context's sizes
    uint32_t hcrw, hcrh, hcow, hcoh;    // the linear-HDR FSR context's sizes (cutscenes before DoF/bloom)
    int reset;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline prep, prep8;
    VkDescriptorSetLayout taa_dsl;
    VkPipelineLayout taa_layout;
    VkPipeline taa_pipe;
    VkDescriptorSetLayout dof_dsl, bloom_dsl;
    VkPipelineLayout dof_layout, bloom_layout;
    VkPipeline dof_pipe, bloom_pipe;
    VkDescriptorSetLayout tm_dsl, dith_dsl;
    VkPipelineLayout tm_layout, dith_layout;
    VkPipeline tm_pipe, dith_pipe;
    VkDescriptorSetLayout cm_e_dsl, cm_p_dsl, cm_a_dsl;
    VkPipelineLayout cm_e_layout, cm_p_layout, cm_a_layout;
    VkPipeline cm_e_pipe, cm_p_pipe, cm_a_pipe;
    Img cm_edges, cm_head;
    Buf cm_ctrl, cm_shapes, cm_heads, cm_nodes;
    uint32_t cm_w, cm_h, cm_max_shapes, cm_max_heads, cm_max_blends;
    int cm_tried, cm_ok;
    VkSampler sampler, lin_sampler;
    Img color, color8, depth, motion, reactive, out_fp16, out; // render-size inputs (FP16 + RGBA8), output-size FP16 + RGBA8
    Img taa_meta, taa_mag;              // cutscene TAA bypass scratch (RGBA8 depth meta, R32F motion magnitude)
    uint32_t taa_w, taa_h;
    Img tm_fp16, tm_sdr;                // tonemap replacement scratch (unquantized FP16 + dithered RGBA8)
    uint32_t tm_w, tm_h;
    VkImage tm_for_img;                 // game's RGBA8 tonemap target that tm_fp16 corresponds to this frame
    uint32_t tm_for_w, tm_for_h;
    VkImageView src_view[SLOTS][3];     // the game images' views each slot's last frame read
    VkImageView taa_view[SLOTS][2];     // cutscene TAA bypass depth + motion views
    VkImageView dof_view[SLOTS][4];     // cutscene DoF composite meta + bokeh + near_coc + ratTex views
    VkImageView bloom_view[SLOTS][2];   // cutscene Bloom (+ optional glare) views
    VkImageView tm_view[SLOTS][3];      // tonemap replacement hdr + 3D LUT + exposure views
    unsigned slot, taa_slot, dof_slot, bloom_slot, tm_slot;
    uint32_t dither_frame;
    int dither_on;
    unsigned dither_ver;
    uint64_t last_ns;
    uint64_t frames;
} T;

// ---- roles

// DLSS and DLAA need Streamline from the start (vk_device.c); without it they fall back to FSR 3.
int vk_tup_mode(void) {
    const char *u = cfg_value("XC3_UPSCALER");
    if (!strcmp(u, "cmaa2")) return VK_TUP_CMAA2;
    int dlss = !strcmp(u, "dlss");
    if (dlss && vk_sl_ready()) return VK_TUP_DLSS;
    return dlss || !strcmp(u, "fsr3") ? VK_TUP_FSR3 : VK_TUP_OFF;
}

// The upscaler that ran in the last half second (VK_TUP_OFF: none, the game's own reconstruction), for the overlay
// (menu.cpp perf_picture). Read without the lock: two words the replay thread writes once a frame.
int vk_tup_running(void) {
    uint64_t last = T.last_ns, now = kern_now_ns();
    return last && now >= last && now - last < 500000000ull ? T.mode : VK_TUP_OFF;
}

int vk_tup_dither_on(void) {
    unsigned v = cfg_version();
    if (v != T.dither_ver || !T.dither_ver) {
        T.dither_ver = v ? v : 1;
        int on = cfg_bool("XC3_DITHER");
        if (on != T.dither_on) {
            T.dither_on = on;
            T.reset = 1;
            if (!on) T.tm_for_img = VK_NULL_HANDLE;
            rt_log("vk: anti-banding dithering: %s", on ? "on (FP16 tonemap + output TPDF-IGN)" : "off");
        }
    }
    return T.dither_on;
}

static const char *mode_name(int m) {
    return m == VK_TUP_DLSS ? "DLSS" : m == VK_TUP_CMAA2 ? "CMAA2" : "FSR 3";
}

static int knob(const char *key) {   // test keys, unset by default
    const char *v = cfg_get(key);
    return v && *v && strcmp(v, "0");
}

// Called for every draw's fragment shader: the hash is kept on the shader (gfx_shader_spirv_fnv), so a draw costs a
// few compares. A 256-entry memo keyed by the shader pointer used to sit here; a town's few thousand fragment shaders
// kept evicting each other, and most draws hashed their SPIR-V again.
int vk_tup_role(const GfxShader *fs) {
    if (!fs) return VK_TUP_NONE;
    uint64_t h = gfx_shader_spirv_fnv(fs);
    // XC3_TUP_DEBUG=1: the fragment shaders of the draws before each one, for when the last draw is found without the
    // first (another translation hashes differently): the eight before it are logged, the first three times.
    static int debug = -1;
    if (debug < 0) debug = knob("XC3_TUP_DEBUG");
    if (debug) {
        static uint64_t recent[8];
        static unsigned n_recent, told_recent;
        if (h == ROLE_HASH[VK_TUP_LAST] && told_recent < 3) {
            told_recent++;
            char b[8 * 20 + 1] = "";
            for (unsigned i = 0; i < 8; i++)
                snprintf(b + strlen(b), sizeof b - strlen(b), " %016llx",
                         (unsigned long long)recent[(n_recent + i) % 8]);
            rt_log("vk: temporal upscale: the fragment shaders of the eight draws before the last one"
                   " (oldest first):%s", b);
        }
        if (recent[(n_recent + 7) % 8] != h) recent[n_recent++ % 8] = h;
    }
    int role = VK_TUP_NONE;
    for (int r = 1; r < VK_TUP_ROLES; r++)
        if (h == ROLE_HASH[r] || h == ROLE_HASH_BIASED[r] || h == ROLE_HASH_INTEL[r]) role = r;
    // The title screen's copy (and some cutscenes'): another shader doing the same job, the reconstruction's output
    // halved into the frame (on the scaled path, into a target of the scene size).
    if (h == 0xe98d22f95e30dbc6ull || h == 0x650fc359e3e3907bull) role = VK_TUP_COPY;
    static unsigned logged;
    if (role && !(logged & 1u << role)) {
        logged |= 1u << role;
        if (role == VK_TUP_COPY && (h == ROLE_HASH[VK_TUP_COPY] || h == ROLE_HASH_INTEL[VK_TUP_COPY]))
            rt_log("vk: temporal upscale: the game's copy of its reconstruction found (fragment shader %016llx)",
                   (unsigned long long)h);
        else
            rt_log("vk: temporal upscale: the game's reconstruction draw %d found (fragment shader %016llx)", role,
                   (unsigned long long)h);
    }
    return role;
}

// ---- set-up

static void ffx_message(uint32_t type, const wchar_t *msg) {
    char b[512];
    size_t n = 0;
    for (; msg && msg[n] && n < sizeof b - 1; n++) b[n] = msg[n] < 128 ? (char)msg[n] : '?';
    b[n] = 0;
    rt_log("vk: FSR %s: %s", type == FFX_API_MESSAGE_TYPE_ERROR ? "error" : "warning", b);
}

static int load_ffx_syms(void *lib, const char *path) {
    T.create = (PfnFfxCreateContext)plat_lib_sym(lib, "ffxCreateContext");
    T.destroy = (PfnFfxDestroyContext)plat_lib_sym(lib, "ffxDestroyContext");
    T.dispatch = (PfnFfxDispatch)plat_lib_sym(lib, "ffxDispatch");
    T.query = (PfnFfxQuery)plat_lib_sym(lib, "ffxQuery");
    if (!T.create || !T.destroy || !T.dispatch || !T.query) {
        rt_log("vk: FSR 3 off: %s lacks the FidelityFX API entry points", path);
        T.create = NULL, T.destroy = NULL, T.dispatch = NULL, T.query = NULL;
        plat_lib_close(lib);
        return 0;
    }
    T.lib = lib;
    return 1;
}

static int load_ffx(void) {
    if (T.ffx_tried) return T.lib != NULL;
    T.ffx_tried = 1;
    char path[1024];
    if (!plat_exe_path(path, sizeof path - 64)) return 0;
    char *slash = strrchr(path, '\\');
    if (!slash) slash = strrchr(path, '/');
    if (!slash) return 0;
#ifdef _WIN32
    strcpy(slash + 1, "amd_fidelityfx_vk.dll");
    void *lib = plat_lib_open(path);
    if (!lib) {
        rt_log("vk: FSR 3 off: %s is missing (tools/fetch_upscalers.py puts it there)", path);
        return 0;
    }
    return load_ffx_syms(lib, path);
#else
    // Prefer ffx-vk-linux (AMD FidelityFX SDK 2.x) when present because it supports both gameplay SDR and cutscene
    // linear-HDR + auto-exposure; fall back to a native Linux libamd_fidelityfx_vk.so build (often SDR-only).
    char dir[1024];
    size_t dlen = (size_t)(slash - path);
    if (dlen < sizeof dir) {
        memcpy(dir, path, dlen);
        dir[dlen] = 0;
        strcpy(slash + 1, "libffx_vk_linux.so");
        void *lib = plat_lib_open(path);
        if (lib) {
            int (*ffx_load)(const char *) = (int (*)(const char *))plat_lib_sym(lib, "ffxvkLoad");
            if (!ffx_load || ffx_load(dir) != 0) {
                const char *(*ffx_err)(void) = (const char *(*)(void))plat_lib_sym(lib, "ffxvkError");
                rt_log("vk: FSR 3: %s failed to load DLLs from %s (%s); trying libamd_fidelityfx_vk.so", path, dir,
                       ffx_load && ffx_err ? ffx_err() : "missing ffxvkLoad");
                plat_lib_close(lib);
            } else if (load_ffx_syms(lib, path)) {
                T.ffx_v2 = 1;
                rt_log("vk: FSR 3: loaded FidelityFX Vulkan upscaler via libffx_vk_linux.so");
                return 1;
            }
        }
    }
    strcpy(slash + 1, "libamd_fidelityfx_vk.so");
    void *lib = plat_lib_open(path);
    if (lib) {
        if (load_ffx_syms(lib, path)) {
            T.ffx_v2 = 0;
            return 1;
        }
        return 0;
    }
    rt_log("vk: FSR 3 off: %s is missing", path);
    return 0;
#endif
}

static int init(VkCtx *c) {
    T.tried = 1;
    T.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!T.push) return 0;
    VkDescriptorSetLayoutBinding b[6];
    for (uint32_t i = 0; i < 6; i++)
        b[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                              .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                      : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 6, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &T.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof tup_prep_spv,
                                   .pCode = tup_prep_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &T.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &T.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &T.sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) {
        rt_log("vk: temporal upscale off: its input pass could not be created");
        return 0;
    }
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = T.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &T.prep);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) {
        rt_log("vk: temporal upscale off: its input pass could not be created");
        return 0;
    }
    VkShaderModuleCreateInfo mi8 = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof tup_prep8_spv,
                                    .pCode = tup_prep8_spv};
    VkShaderModule m8 = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi8, NULL, &m8) == VK_SUCCESS) {
        VkComputePipelineCreateInfo ci8 = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                           .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                     .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m8, .pName = "main"},
                                           .layout = T.layout};
        if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci8, NULL, &T.prep8) != VK_SUCCESS)
            T.prep8 = VK_NULL_HANDLE;
        vkDestroyShaderModule(c->device, m8, NULL);
    }
    // Cutscene HDR TAA bypass metadata pass (tup_taa_meta.comp): depth + motion -> RGBA8 meta + R32F magnitude.
    VkDescriptorSetLayoutBinding tb[4];
    for (uint32_t i = 0; i < 4; i++)
        tb[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                               .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                       : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    VkDescriptorSetLayoutCreateInfo tdci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                            .bindingCount = 4, .pBindings = tb};
    VkPushConstantRange tpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
    VkPipelineLayoutCreateInfo tli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &T.taa_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &tpr};
    VkShaderModuleCreateInfo tmi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof tup_taa_meta_spv,
                                    .pCode = tup_taa_meta_spv};
    VkShaderModule tm = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &tdci, NULL, &T.taa_dsl) == VK_SUCCESS &&
        vkCreatePipelineLayout(c->device, &tli, NULL, &T.taa_layout) == VK_SUCCESS &&
        vkCreateShaderModule(c->device, &tmi, NULL, &tm) == VK_SUCCESS) {
        VkComputePipelineCreateInfo tci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                           .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                     .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = tm, .pName = "main"},
                                           .layout = T.taa_layout};
        if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &tci, NULL, &T.taa_pipe) != VK_SUCCESS)
            T.taa_pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(c->device, tm, NULL);
    }
    if (!T.taa_pipe) rt_log("vk: temporal upscale: cutscene TAA bypass pass could not be created");

    // Linear clamp sampler for 3D LUT trilinear lookup in tup_tonemap.comp.
    VkSamplerCreateInfo lsi = si;
    lsi.magFilter = lsi.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(c->device, &lsi, NULL, &T.lin_sampler) != VK_SUCCESS) T.lin_sampler = VK_NULL_HANDLE;

    // Output-resolution FP16 -> RGBA8 quantization + TPDF-IGN dither pass (tup_dither.comp).
    VkDescriptorSetLayoutBinding db[2] = {
        {.binding = 0, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {.binding = 1, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    };
    VkDescriptorSetLayoutCreateInfo ddci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                            .bindingCount = 2, .pBindings = db};
    VkPushConstantRange dpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo dli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &T.dith_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &dpr};
    VkShaderModuleCreateInfo dmi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof tup_dither_spv,
                                    .pCode = tup_dither_spv};
    VkShaderModule dm = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &ddci, NULL, &T.dith_dsl) == VK_SUCCESS &&
        vkCreatePipelineLayout(c->device, &dli, NULL, &T.dith_layout) == VK_SUCCESS &&
        vkCreateShaderModule(c->device, &dmi, NULL, &dm) == VK_SUCCESS) {
        VkComputePipelineCreateInfo dci2 = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = dm, .pName = "main"},
                                            .layout = T.dith_layout};
        if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &dci2, NULL, &T.dith_pipe) != VK_SUCCESS)
            T.dith_pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(c->device, dm, NULL);
    }
    if (!T.dith_pipe) {
        rt_log("vk: temporal upscale off: its output dither pass could not be created");
        return 0;
    }

    // Tonemap + 3D LUT pass (tup_tonemap.comp): writes unquantized RGBA16F + dithered RGBA8.
    VkDescriptorSetLayoutBinding mb[5];
    for (uint32_t i = 0; i < 5; i++)
        mb[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                               .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                       : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    VkDescriptorSetLayoutCreateInfo mdci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                            .bindingCount = 5, .pBindings = mb};
    VkPushConstantRange mpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 28};
    VkPipelineLayoutCreateInfo mli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &T.tm_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &mpr};
    VkShaderModuleCreateInfo mmi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof tup_tonemap_spv,
                                    .pCode = tup_tonemap_spv};
    VkShaderModule mm = VK_NULL_HANDLE;
    if (T.lin_sampler &&
        vkCreateDescriptorSetLayout(c->device, &mdci, NULL, &T.tm_dsl) == VK_SUCCESS &&
        vkCreatePipelineLayout(c->device, &mli, NULL, &T.tm_layout) == VK_SUCCESS &&
        vkCreateShaderModule(c->device, &mmi, NULL, &mm) == VK_SUCCESS) {
        VkComputePipelineCreateInfo mci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                           .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                     .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mm, .pName = "main"},
                                           .layout = T.tm_layout};
        if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &mci, NULL, &T.tm_pipe) != VK_SUCCESS)
            T.tm_pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(c->device, mm, NULL);
    }
    if (!T.tm_pipe) rt_log("vk: anti-banding: tonemap pass could not be created");

    // Cutscene output-resolution DoF composite (tup_cut_dof.comp): meta + bokeh + near_coc + ratTex + hdr_inout.
    VkDescriptorSetLayoutBinding dofb[5];
    for (uint32_t i = 0; i < 5; i++)
        dofb[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                                 .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                         : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    VkDescriptorSetLayoutCreateInfo dofdci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                              .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                              .bindingCount = 5, .pBindings = dofb};
    VkPushConstantRange dofpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 80};
    VkPipelineLayoutCreateInfo dofli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                        .pSetLayouts = &T.dof_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &dofpr};
    VkShaderModuleCreateInfo dofmi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof tup_cut_dof_spv,
                                      .pCode = tup_cut_dof_spv};
    VkShaderModule dofm = VK_NULL_HANDLE;
    if (T.lin_sampler &&
        vkCreateDescriptorSetLayout(c->device, &dofdci, NULL, &T.dof_dsl) == VK_SUCCESS &&
        vkCreatePipelineLayout(c->device, &dofli, NULL, &T.dof_layout) == VK_SUCCESS &&
        vkCreateShaderModule(c->device, &dofmi, NULL, &dofm) == VK_SUCCESS) {
        VkComputePipelineCreateInfo dofci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                             .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                       .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = dofm, .pName = "main"},
                                             .layout = T.dof_layout};
        if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &dofci, NULL, &T.dof_pipe) != VK_SUCCESS)
            T.dof_pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(c->device, dofm, NULL);
    }

    // Cutscene output-resolution Bloom (+ optional Glare) additive composite (tup_cut_bloom.comp).
    VkDescriptorSetLayoutBinding blb[3] = {
        {.binding = 0, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {.binding = 1, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        {.binding = 2, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    };
    VkDescriptorSetLayoutCreateInfo bldci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                             .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                             .bindingCount = 3, .pBindings = blb};
    VkPushConstantRange blpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo blli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                       .pSetLayouts = &T.bloom_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &blpr};
    VkShaderModuleCreateInfo blmi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof tup_cut_bloom_spv,
                                     .pCode = tup_cut_bloom_spv};
    VkShaderModule blm = VK_NULL_HANDLE;
    if (T.lin_sampler &&
        vkCreateDescriptorSetLayout(c->device, &bldci, NULL, &T.bloom_dsl) == VK_SUCCESS &&
        vkCreatePipelineLayout(c->device, &blli, NULL, &T.bloom_layout) == VK_SUCCESS &&
        vkCreateShaderModule(c->device, &blmi, NULL, &blm) == VK_SUCCESS) {
        VkComputePipelineCreateInfo blci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = blm, .pName = "main"},
                                            .layout = T.bloom_layout};
        if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &blci, NULL, &T.bloom_pipe) != VK_SUCCESS)
            T.bloom_pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(c->device, blm, NULL);
    }
    return T.ok = 1;
}

static void img_free(VkCtx *c, Img *i) {
    if (i->view) vkDestroyImageView(c->device, i->view, NULL);
    if (i->image) vmaDestroyImage(c->vma, i->image, i->alloc);
    memset(i, 0, sizeof *i);
}

static int img_make_usage(VkCtx *c, Img *i, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &i->image, &i->alloc, NULL) != VK_SUCCESS) return i->image = VK_NULL_HANDLE, 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i->image,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    return vkCreateImageView(c->device, &vi, NULL, &i->view) == VK_SUCCESS;
}

static int img_make(VkCtx *c, Img *i, VkFormat fmt, uint32_t w, uint32_t h) {
    return img_make_usage(c, i, fmt, w, h,
                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
}

static void ffx_free(void) {
    if (T.ctx) T.destroy(&T.ctx, NULL);
    if (T.hdr_ctx) T.destroy(&T.hdr_ctx, NULL);
    T.ctx = NULL;
    T.hdr_ctx = NULL;
    T.crw = T.crh = T.cow = T.coh = 0;
    T.hcrw = T.hcrh = T.hcow = T.hcoh = 0;
}

static void img_defer(Img *i) {
    if (i->view) vk_defer_view(i->view);
    if (i->image) vk_defer_image(i->image, i->alloc);
    memset(i, 0, sizeof *i);
}

static void buf_free(VkCtx *c, Buf *b) {
    if (b->buf) vmaDestroyBuffer(c->vma, b->buf, b->alloc);
    memset(b, 0, sizeof *b);
}

static int buf_make(VkCtx *c, Buf *b, VkDeviceSize size, VkBufferUsageFlags usage) {
    VkBufferCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateBuffer(c->vma, &ci, &ai, &b->buf, &b->alloc, NULL) != VK_SUCCESS) return b->buf = VK_NULL_HANDLE, 0;
    b->size = size;
    return 1;
}

static int make_cs_pipe(VkCtx *c, const VkDescriptorSetLayoutBinding *b, uint32_t nb, uint32_t pc_bytes,
                        const uint32_t *spv, size_t spv_bytes, VkDescriptorSetLayout *dsl, VkPipelineLayout *pl,
                        VkPipeline *pipe) {
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = nb, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = dsl, .pushConstantRangeCount = pc_bytes ? 1u : 0u,
                                     .pPushConstantRanges = pc_bytes ? &pr : NULL};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_bytes, .pCode = spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, pl) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        return 0;
    VkComputePipelineCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                       .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                 .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                       .layout = *pl};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pci, NULL, pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

static void cmaa2_res_free(VkCtx *c) {
    img_free(c, &T.cm_edges), img_free(c, &T.cm_head);
    buf_free(c, &T.cm_ctrl), buf_free(c, &T.cm_shapes), buf_free(c, &T.cm_heads), buf_free(c, &T.cm_nodes);
    T.cm_w = T.cm_h = T.cm_max_shapes = T.cm_max_heads = T.cm_max_blends = 0;
}

static int ensure_cmaa2(VkCtx *c, uint32_t rw, uint32_t rh) {
    if (!T.cm_tried) {
        T.cm_tried = 1;
        VkDescriptorSetLayoutBinding eb[6] = {
            {.binding = 0, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
            {.binding = 1, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {.binding = 2, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {.binding = 3, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {.binding = 4, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {.binding = 5, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        };
        VkDescriptorSetLayoutBinding pb[7] = {
            {.binding = 0, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
            {.binding = 1, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
            {.binding = 2, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {.binding = 3, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {.binding = 4, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {.binding = 5, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {.binding = 6, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        };
        VkDescriptorSetLayoutBinding ab[5] = {
            {.binding = 0, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {.binding = 1, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            {.binding = 2, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {.binding = 3, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {.binding = 4, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        };
        T.cm_ok = make_cs_pipe(c, eb, 6, 16, cmaa2_edges_spv, sizeof cmaa2_edges_spv,
                               &T.cm_e_dsl, &T.cm_e_layout, &T.cm_e_pipe) &&
                  make_cs_pipe(c, pb, 7, 16, cmaa2_process_spv, sizeof cmaa2_process_spv,
                               &T.cm_p_dsl, &T.cm_p_layout, &T.cm_p_pipe) &&
                  make_cs_pipe(c, ab, 5, 0, cmaa2_apply_spv, sizeof cmaa2_apply_spv,
                               &T.cm_a_dsl, &T.cm_a_layout, &T.cm_a_pipe);
        if (!T.cm_ok) rt_log("vk: CMAA2: compute pipelines could not be created");
    }
    if (!T.cm_ok) return 0;
    if (T.cm_edges.image && rw <= T.cm_w && rh <= T.cm_h) return 1;
    if (T.cm_edges.image) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        cmaa2_res_free(c);
    }
    uint32_t pixels = rw * rh;
    uint32_t ms = pixels / 2 + 256, mh = pixels / 2 + 256, mb = pixels + 256;
    if (!img_make_usage(c, &T.cm_edges, VK_FORMAT_R8_UINT, rw, rh, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !img_make_usage(c, &T.cm_head, VK_FORMAT_R32_UINT, rw, rh, VK_IMAGE_USAGE_STORAGE_BIT) ||
        !buf_make(c, &T.cm_ctrl, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !buf_make(c, &T.cm_shapes, (VkDeviceSize)ms * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !buf_make(c, &T.cm_heads, (VkDeviceSize)mh * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !buf_make(c, &T.cm_nodes, (VkDeviceSize)mb * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
        cmaa2_res_free(c);
        return 0;
    }
    T.cm_w = rw, T.cm_h = rh, T.cm_max_shapes = ms, T.cm_max_heads = mh, T.cm_max_blends = mb;
    return 1;
}

static void mem_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 ss, VkAccessFlags2 sa,
                        VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = ss, .srcAccessMask = sa, .dstStageMask = ds, .dstAccessMask = da};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

static void ctx_free(VkCtx *c) {
    ffx_free();
    img_free(c, &T.color), img_free(c, &T.color8), img_free(c, &T.depth), img_free(c, &T.motion), img_free(c, &T.reactive);
    img_free(c, &T.out_fp16), img_free(c, &T.out);
    T.rw = T.rh = T.ow = T.oh = 0;
}

// The FidelityFX Vulkan backend loads its device functions through this and calls some without a NULL check: the
// KHR aliases of functions core since Vulkan 1.1 (vkGetBufferMemoryRequirements2KHR), which the device has only when
// their extension is enabled, and the debug-utils names and labels, which exist only with the validation layer. The
// aliases fall back to the core name; the debug functions become no-ops.
static VkResult VKAPI_PTR ffx_no_name(VkDevice d, const VkDebugUtilsObjectNameInfoEXT *i) {
    (void)d, (void)i;
    return VK_SUCCESS;
}
static void VKAPI_PTR ffx_no_label(VkCommandBuffer cb, const VkDebugUtilsLabelEXT *l) { (void)cb, (void)l; }
static void VKAPI_PTR ffx_no_label_end(VkCommandBuffer cb) { (void)cb; }

static PFN_vkVoidFunction VKAPI_PTR ffx_proc(VkDevice d, const char *name) {
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(d, name);
    if (f) return f;
    size_t n = strlen(name);
    if (n > 3 && n < 128 && !strcmp(name + n - 3, "KHR")) {
        char core[128];
        memcpy(core, name, n - 3), core[n - 3] = 0;
        if ((f = vkGetDeviceProcAddr(d, core))) return f;
    }
    if (!strcmp(name, "vkSetDebugUtilsObjectNameEXT")) return (PFN_vkVoidFunction)ffx_no_name;
    if (!strcmp(name, "vkCmdBeginDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)ffx_no_label;
    if (!strcmp(name, "vkCmdEndDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)ffx_no_label_end;
    if (knob("XC3_TUP_DEBUG")) rt_log("vk: FSR 3: the device has no %s", name);
    return NULL;
}

// Our images for a render size of rw x rh and an output of ow x oh. The render images only grow: a smaller render size
// (a scene drawn smaller than before) uses their top left part, so the upscaler keeps its context and its history. A new
// size waits for the device: earlier frames may still read the old images and the old FSR context's resources.
static int ensure_images(VkCtx *c, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh) {
    if (T.color.image && rw <= T.rw && rh <= T.rh && T.ow == ow && T.oh == oh) return 1;
    if (T.color.image && T.ow == ow && T.oh == oh) rw = rw > T.rw ? rw : T.rw, rh = rh > T.rh ? rh : T.rh;
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    vk_queue_unlock();
    ctx_free(c);
    VkFormatProperties rfp;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R8_UNORM, &rfp);
    VkImageUsageFlags r_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (rfp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) r_usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (!img_make(c, &T.color, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh) ||
        !img_make(c, &T.color8, VK_FORMAT_R8G8B8A8_UNORM, rw, rh) || !img_make(c, &T.depth, VK_FORMAT_R32_SFLOAT, rw, rh) ||
        !img_make(c, &T.motion, VK_FORMAT_R16G16_SFLOAT, rw, rh) ||
        !img_make_usage(c, &T.reactive, VK_FORMAT_R8_UNORM, rw, rh, r_usage) ||
        !img_make(c, &T.out_fp16, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh) ||
        !img_make(c, &T.out, VK_FORMAT_R8G8B8A8_UNORM, ow, oh)) {
        rt_log("vk: temporal upscale: its images could not be created");
        ctx_free(c);
        return 0;
    }
    T.rw = rw, T.rh = rh, T.ow = ow, T.oh = oh;
    T.reset = 1;
    return 1;
}

static int ensure_ffx_mode(VkCtx *c, int hdr) {
    ffxContext *pctx = hdr ? &T.hdr_ctx : &T.ctx;
    uint32_t *prw = hdr ? &T.hcrw : &T.crw, *prh = hdr ? &T.hcrh : &T.crh;
    uint32_t *pow = hdr ? &T.hcow : &T.cow, *poh = hdr ? &T.hcoh : &T.coh;
    if (*pctx && *prw == T.rw && *prh == T.rh && *pow == T.ow && *poh == T.oh) return 1;
    if (!load_ffx()) return 0;
    if (*pctx) {
        T.destroy(pctx, NULL);
        *pctx = NULL;
        *prw = *prh = *pow = *poh = 0;
    }
    struct ffxCreateBackendVKDesc be = {
        .header = {.type = T.ffx_v2 ? FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_V2
                                    : FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK},
        .vkDevice = c->device, .vkPhysicalDevice = c->phys, .vkDeviceProcAddr = ffx_proc};
    // hdr = 0 (gameplay post-tonemap): non-linear gamma-encoded colour (no auto-exposure).
    // hdr = 1 (cutscenes before DoF/bloom/tonemap): true linear HDR colour with auto-exposure.
    uint32_t flags =
        (hdr ? (FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE)
             : FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE) |
        FFX_UPSCALE_ENABLE_DEPTH_INFINITE;
    struct ffxCreateContextDescUpscale cd = {.header = {.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE,
                                                        .pNext = &be.header},
                                             .flags = flags,
                                             .maxRenderSize = {T.rw, T.rh}, .maxUpscaleSize = {T.ow, T.oh},
                                             .fpMessage = ffx_message};
    if (knob("XC3_TUP_DEBUG")) cd.flags |= FFX_UPSCALE_ENABLE_DEBUG_CHECKING;
    ffxReturnCode_t rc = T.create(pctx, &cd.header, NULL);
    if (rc != FFX_API_RETURN_OK) {
        rt_log("vk: FSR 3%s: ffxCreateContext failed (%u)", hdr ? " (HDR)" : "", rc);
        *pctx = NULL;
        return 0;
    }
    *prw = T.rw, *prh = T.rh, *pow = T.ow, *poh = T.oh;
    T.reset = 1;
    return 1;
}

// ---- per frame

static void barrier(VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
                    VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                               .subresourceRange = {aspect, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static VkImageView src_view(VkCtx *c, const VkTupImage *i, VkFormat fmt, VkImageAspectFlags aspect) {
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i->image,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {aspect, 0, 1, 0, 1}};
    VkImageView v = VK_NULL_HANDLE;
    return vkCreateImageView(c->device, &vi, NULL, &v) == VK_SUCCESS ? v : VK_NULL_HANDLE;
}

static struct FfxApiResource res(const Img *i, uint32_t fmt, uint32_t w, uint32_t h, int uav) {
    struct FfxApiResource r = {.resource = (void *)i->image, .state = FFX_API_RESOURCE_STATE_UNORDERED_ACCESS};
    r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
    r.description.format = fmt;
    r.description.width = w, r.description.height = h, r.description.depth = 1;
    r.description.mipCount = 1;
    r.description.usage = uav ? FFX_API_RESOURCE_USAGE_UAV : FFX_API_RESOURCE_USAGE_READ_ONLY;
    return r;
}

// T.out (ow x oh, just written by the upscaler, GENERAL) copied into the ring slot of frame id.
static void hudless_keep(VkCtx *c, VkCommandBuffer cb, uint64_t id, uint32_t ow, uint32_t oh) {
    if (HL.w != ow || HL.h != oh) {   // a new frame size: earlier presents may still read the old images
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        for (int i = 0; i < HL_RING; i++) img_free(c, &HL.img[i]), HL.id[i] = 0;
        HL.w = HL.h = 0;
        for (int i = 0; i < HL_RING; i++)
            if (!img_make(c, &HL.img[i], VK_FORMAT_R8G8B8A8_UNORM, ow, oh)) {
                rt_log("vk: frame generation: the HUD-less picture's images could not be created");
                for (int k = 0; k < HL_RING; k++) img_free(c, &HL.img[k]);
                return;
            }
        HL.w = ow, HL.h = oh;
        rt_log("vk: the picture without the HUD is kept for frame generation and HDR (%ux%u)", ow, oh);
    }
    unsigned s = (unsigned)(id % HL_RING);
    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, HL.img[s].image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {ow, oh, 1}};
    vkCmdCopyImage(cb, T.out.image, G, HL.img[s].image, G, 1, &cp);
    barrier(cb, HL.img[s].image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL,
            VK_ACCESS_2_MEMORY_READ_BIT);
    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, 0, ALL, 0);   // the next frame's writes wait for the read
    HL.id[s] = id + 1;
}

// The scaled path skips the game's reconstruction, so its target would keep a picture from before the upscaler took
// over: the game's copy (vk_exec_draw.c tup_draw, VK_TUP_COPY) and other passes read it after the reconstruction (the
// title screen's 5ece73588fdabea6, scenes with effects of their own), and with DLAA such a pass drew that frozen picture
// over the result tup_fixup put into the frame while the interface went on moving (issue #25). So the result also goes
// into that target at its size (twice the scene's): whole multiples with the nearest filter, so the game's halving gives
// back the result's pixels.
static void game_out_fill(VkCtx *c, VkCommandBuffer cb, const VkTupImage *g, uint32_t ow, uint32_t oh) {
    static VkFormat checked;
    static int blit_ok;
    if (!g->image || !g->w || !g->h) return;
    if (g->format != checked) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->phys, g->format, &fp);
        checked = g->format;
        blit_ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
        if (!blit_ok) rt_log("vk: temporal upscale: the reconstruction's target (format %d) takes no blit", (int)g->format);
    }
    if (!blit_ok) return;
    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, g->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    int whole = g->w % ow == 0 && g->h % oh == 0;
    static uint32_t lw, lh;
    if ((g->w != lw || g->h != lh) && knob("XC3_TUP_DEBUG"))
        rt_log("vk: temporal upscale: the result also goes into the reconstruction's %ux%u target (%s)", g->w, g->h,
               whole ? "nearest" : "linear");
    lw = g->w, lh = g->h;
    VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0}, {(int32_t)ow, (int32_t)oh, 1}},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0}, {(int32_t)g->w, (int32_t)g->h, 1}}};
    vkCmdBlitImage(cb, T.out.image, G, g->image, G, 1, &bl, whole ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    barrier(cb, g->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, VK_ACCESS_2_MEMORY_READ_BIT);
}

static volatile int halton_off;

// ---- XC3_GPU_PASSES=1: GPU sub-stage timing for vk_tup_record (prep / upscale / dither / game_out_fill)
#define TUP_PT_SLOTS 128
static struct {
    int on;
    VkQueryPool pool;
    uint32_t next;
    double period;
    PlatMutex lock;
    uint64_t prep_ns, up_ns, dith_ns, fill_ns, frames;
} TP_PROF = {.on = -1, .lock = PLAT_MUTEX_INIT};

typedef struct { uint32_t base; uint8_t hdr, no_dith; } TupPtRec;

static int tup_pt_on(VkCtx *c) {
    if (TP_PROF.on >= 0) return TP_PROF.on;
    const char *e = cfg_get("XC3_GPU_PASSES");
    TP_PROF.on = 0;
    if (!e || *e != '1') return 0;
    VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                .queryCount = TUP_PT_SLOTS * 5};
    if (vkCreateQueryPool(c->device, &qi, NULL, &TP_PROF.pool) != VK_SUCCESS) return 0;
    TP_PROF.period = c->props.limits.timestampPeriod;
    TP_PROF.on = 1;
    return 1;
}

static void tup_pt_cb(void *arg) {
    TupPtRec *r = arg;
    VkCtx *c = vk_ctx();
    uint64_t t[5] = {0};
    uint32_t cnt = r->hdr ? 3 : r->no_dith ? 4 : 5;
    if (TP_PROF.pool && vkGetQueryPoolResults(c->device, TP_PROF.pool, r->base, cnt, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        plat_mutex_lock(&TP_PROF.lock);
        if (t[1] >= t[0]) TP_PROF.prep_ns += (uint64_t)((double)(t[1] - t[0]) * TP_PROF.period);
        if (t[2] >= t[1]) TP_PROF.up_ns += (uint64_t)((double)(t[2] - t[1]) * TP_PROF.period);
        if (!r->hdr) {
            if (r->no_dith) {
                if (t[3] >= t[2]) TP_PROF.fill_ns += (uint64_t)((double)(t[3] - t[2]) * TP_PROF.period);
            } else {
                if (t[3] >= t[2]) TP_PROF.dith_ns += (uint64_t)((double)(t[3] - t[2]) * TP_PROF.period);
                if (t[4] >= t[3]) TP_PROF.fill_ns += (uint64_t)((double)(t[4] - t[3]) * TP_PROF.period);
            }
        }
        if (++TP_PROF.frames >= 120) {
            double f = (double)TP_PROF.frames * 1e6;
            double p = TP_PROF.prep_ns / f, u = TP_PROF.up_ns / f, d = TP_PROF.dith_ns / f, fl = TP_PROF.fill_ns / f;
            rt_log("gpu tup: %llu frames: prep %.3f ms, upscale %.3f ms, dither/conv %.3f ms, game_out/copy %.3f ms (total %.3f ms)",
                   (unsigned long long)TP_PROF.frames, p, u, d, fl, p + u + d + fl);
            TP_PROF.prep_ns = TP_PROF.up_ns = TP_PROF.dith_ns = TP_PROF.fill_ns = TP_PROF.frames = 0;
        }
        plat_mutex_unlock(&TP_PROF.lock);
    }
    free(r);
}

int vk_tup_record(VkCommandBuffer cb, const VkTupFrame *f) {
    VkCtx *c = vk_ctx();
    if (!T.tried) init(c);
    int mode = vk_tup_mode();
    if (mode == VK_TUP_OFF) return 0;
    int col_ok = f->hdr ? (f->color.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                           f->color.format == VK_FORMAT_R16G16B16A16_SFLOAT)
                        : (f->color.format == VK_FORMAT_R8G8B8A8_UNORM);
    if (!T.ok || !col_ok || (!f->own_out && !f->hdr && f->out.format != VK_FORMAT_R8G8B8A8_UNORM)) {
        if (!f->hdr) __atomic_store_n(&halton_off, 1, __ATOMIC_RELEASE);
        return 0;
    }
    uint32_t rw = f->color.w, rh = f->color.h, ow = f->out.w, oh = f->out.h;
    if (f->rw && f->rh) {   // the game's dynamic resolution drew a smaller scene into the same targets
        static uint32_t lw, lh;
        if ((f->rw != lw || f->rh != lh) && knob("XC3_TUP_DEBUG"))
            rt_log("vk: temporal upscale: the scene drew %ux%u of %ux%u", f->rw, f->rh, rw, rh);
        lw = f->rw, lh = f->rh;
        rw = f->rw, rh = f->rh;
    }
    if (mode == VK_TUP_CMAA2) {
        if (f->hdr) return 0;
        if (!ensure_images(c, rw, rh, ow, oh) || !ensure_cmaa2(c, rw, rh)) return 0;
        if (mode != T.mode) T.reset = 1, T.mode = mode;
        int use_fp16 = T.tm_for_img != VK_NULL_HANDLE && f->color.image == T.tm_for_img &&
                       T.tm_for_w >= rw && T.tm_for_h >= rh && T.tm_fp16.view != VK_NULL_HANDLE;
        T.tm_for_img = VK_NULL_HANDLE;
        unsigned s = T.slot++ % SLOTS;
        for (int k = 0; k < 3; k++)
            if (T.src_view[s][k]) vkDestroyImageView(c->device, T.src_view[s][k], NULL), T.src_view[s][k] = VK_NULL_HANDLE;
        VkImageView src_v = use_fp16 ? T.tm_fp16.view : (T.src_view[s][0] = src_view(c, &f->color, f->color.format, VK_IMAGE_ASPECT_COLOR_BIT));
        if (!src_v) return 0;
        VkImage src_img = use_fp16 ? T.tm_fp16.image : f->color.image;
        int direct = (rw == ow && rh == oh);
        const Img *dst_img = direct ? &T.out : &T.color8;

        uint64_t pt_fence = tup_pt_on(c) ? vk_exec_recording_fence() : 0;
        uint32_t pt_base = 0;
        if (pt_fence) {
            pt_base = (TP_PROF.next++ % TUP_PT_SLOTS) * 5;
            vkCmdResetQueryPool(cb, TP_PROF.pool, pt_base, 5);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base + 1);
        }

        const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                    XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                    IND = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
        vkCmdFillBuffer(cb, T.cm_ctrl.buf, 0, 36, 0);
        mem_barrier(cb, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        barrier(cb, src_img, VK_IMAGE_ASPECT_COLOR_BIT, G, G, use_fp16 ? CS : ALL,
                use_fp16 ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        barrier(cb, dst_img->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        barrier(cb, T.cm_edges.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, CS,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        barrier(cb, T.cm_head.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, CS,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        VkDescriptorBufferInfo bi_ctrl = {T.cm_ctrl.buf, 0, T.cm_ctrl.size};
        VkDescriptorBufferInfo bi_sh = {T.cm_shapes.buf, 0, T.cm_shapes.size};
        VkDescriptorBufferInfo bi_hd = {T.cm_heads.buf, 0, T.cm_heads.size};
        VkDescriptorBufferInfo bi_nd = {T.cm_nodes.buf, 0, T.cm_nodes.size};

        // Pass 1: edge detection + unmodified copy + candidate list
        VkDescriptorImageInfo eii[4] = {{T.sampler, src_v, G},
                                        {VK_NULL_HANDLE, dst_img->view, G},
                                        {VK_NULL_HANDLE, T.cm_edges.view, G},
                                        {VK_NULL_HANDLE, T.cm_head.view, G}};
        VkWriteDescriptorSet ewd[6] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &eii[0]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &eii[1]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &eii[2]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &eii[3]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ctrl},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_sh},
        };
        struct { int32_t w, h; uint32_t max_shapes; float edge_thresh; } epc = {(int32_t)rw, (int32_t)rh, T.cm_max_shapes, 0.07f};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.cm_e_pipe);
        rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.cm_e_layout, 0, 6, ewd);
        vkCmdPushConstants(cb, T.cm_e_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof epc, &epc);
        vkCmdDispatch(cb, (rw + 15) / 16, (rh + 15) / 16, 1);

        mem_barrier(cb, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, IND | CS,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

        // Pass 2: Z-shape and L-corner processing (indirect)
        VkDescriptorImageInfo pii[3] = {{T.sampler, src_v, G},
                                        {T.sampler, T.cm_edges.view, G},
                                        {VK_NULL_HANDLE, T.cm_head.view, G}};
        VkWriteDescriptorSet pwd[7] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pii[0]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pii[1]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &pii[2]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ctrl},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_sh},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_hd},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_nd},
        };
        struct { int32_t w, h; uint32_t max_heads, max_blends; } ppc = {(int32_t)rw, (int32_t)rh, T.cm_max_heads, T.cm_max_blends};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.cm_p_pipe);
        rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.cm_p_layout, 0, 7, pwd);
        vkCmdPushConstants(cb, T.cm_p_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof ppc, &ppc);
        vkCmdDispatchIndirect(cb, T.cm_ctrl.buf, 0);

        mem_barrier(cb, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, IND | CS,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

        // Pass 3: deferred color resolve (indirect)
        VkDescriptorImageInfo aii[2] = {{VK_NULL_HANDLE, dst_img->view, G}, {VK_NULL_HANDLE, T.cm_head.view, G}};
        VkWriteDescriptorSet awd[5] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &aii[0]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &aii[1]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_ctrl},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_hd},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_nd},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.cm_a_pipe);
        rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.cm_a_layout, 0, 5, awd);
        vkCmdDispatchIndirect(cb, T.cm_ctrl.buf, 16);

        VkPipelineStageFlags2 out_src_stage = CS;
        VkAccessFlags2 out_src_access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        if (!direct) {
            barrier(cb, T.color8.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, XF,
                    VK_ACCESS_2_TRANSFER_READ_BIT);
            barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0}, {(int32_t)rw, (int32_t)rh, 1}},
                              .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0}, {(int32_t)ow, (int32_t)oh, 1}}};
            vkCmdBlitImage(cb, T.color8.image, G, T.out.image, G, 1, &bl, VK_FILTER_LINEAR);
            out_src_stage = XF;
            out_src_access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
        if (pt_fence) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base + 2);
        if (f->own_out) {
            barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, out_src_stage, out_src_access, ALL,
                    VK_ACCESS_2_MEMORY_READ_BIT);
            game_out_fill(c, cb, &f->game_out, ow, oh);
        } else {
            barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, out_src_stage, out_src_access, XF,
                    VK_ACCESS_2_TRANSFER_READ_BIT);
            barrier(cb, f->out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                              .extent = {ow, oh, 1}};
            vkCmdCopyImage(cb, T.out.image, G, f->out.image, G, 1, &cp);
            barrier(cb, f->out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }
        if (pt_fence) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base + 3);
            TupPtRec *pr = malloc(sizeof *pr);
            if (pr) *pr = (TupPtRec){pt_base, 0, 1}, vk_completion_add(pt_fence, tup_pt_cb, pr);
        }
        if (!use_fp16) barrier(cb, f->color.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
        if (vk_fg_mode() != VK_FG_OFF || vk_hdr_active()) hudless_keep(c, cb, vk_fg_frame(), ow, oh);
        T.frames++;
        if (T.logged_mode != mode) {
            T.logged_mode = mode;
            rt_log("vk: CMAA2 runs in place of the game's reconstruction, %ux%u to %ux%u (spatial, unjittered)", rw, rh, ow, oh);
        }
        return 1;
    }
    if (f->depth.w < rw || f->depth.h < rh || f->motion.w < rw || f->motion.h < rh || !ensure_images(c, rw, rh, ow, oh)) {
        if (!f->hdr) __atomic_store_n(&halton_off, 1, __ATOMIC_RELEASE);
        return 0;
    }
    if (mode == VK_TUP_FSR3 && !ensure_ffx_mode(c, f->hdr)) {
        if (!f->hdr) __atomic_store_n(&halton_off, 1, __ATOMIC_RELEASE);
        return 0;
    }
    if (mode != T.mode) T.reset = 1, T.mode = mode;   // the other upscaler's history is not this one's
    int use_fp16 = !f->hdr && T.tm_for_img != VK_NULL_HANDLE && f->color.image == T.tm_for_img &&
                   T.tm_for_w >= rw && T.tm_for_h >= rh && T.tm_fp16.view != VK_NULL_HANDLE;
    if (!f->hdr) T.tm_for_img = VK_NULL_HANDLE;
    int fp16_io = f->hdr || use_fp16 || vk_tup_dither_on() || !T.prep8;
    const Img *col_img = fp16_io ? &T.color : &T.color8;
    const Img *out_img = fp16_io ? &T.out_fp16 : &T.out;
    unsigned s = T.slot++ % SLOTS;
    for (int k = 0; k < 3; k++)
        if (T.src_view[s][k]) vkDestroyImageView(c->device, T.src_view[s][k], NULL), T.src_view[s][k] = VK_NULL_HANDLE;
    VkImageView *sv = T.src_view[s];
    if (!use_fp16) sv[0] = src_view(c, &f->color, f->color.format, VK_IMAGE_ASPECT_COLOR_BIT);
    sv[1] = src_view(c, &f->depth, f->depth.format, VK_IMAGE_ASPECT_DEPTH_BIT);
    sv[2] = src_view(c, &f->motion, f->motion.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if ((!use_fp16 && !sv[0]) || !sv[1] || !sv[2]) {
        if (!f->hdr) __atomic_store_n(&halton_off, 1, __ATOMIC_RELEASE);
        return 0;
    }

    uint64_t pt_fence = tup_pt_on(c) ? vk_exec_recording_fence() : 0;
    uint32_t pt_base = 0;
    if (pt_fence) {
        pt_base = (TP_PROF.next++ % TUP_PT_SLOTS) * 5;
        vkCmdResetQueryPool(cb, TP_PROF.pool, pt_base, 5);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base);
    }

    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    // the game's writes to the inputs become visible to the input pass; the previous frame's use of our images ends
    if (use_fp16)
        barrier(cb, T.tm_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    else
        barrier(cb, f->color.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, f->depth.image, f->depth.aspect, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, f->motion.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    const Img *ours[3] = {col_img, &T.depth, &T.motion};
    for (int k = 0; k < 3; k++)
        barrier(cb, ours[k]->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDescriptorImageInfo ii[6] = {{T.sampler, use_fp16 ? T.tm_fp16.view : sv[0], G}, {T.sampler, sv[1], G}, {T.sampler, sv[2], G},
                                   {VK_NULL_HANDLE, col_img->view, G}, {VK_NULL_HANDLE, T.depth.view, G},
                                   {VK_NULL_HANDLE, T.motion.view, G}};
    VkWriteDescriptorSet w[6];
    for (uint32_t i = 0; i < 6; i++)
        w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                      .descriptorCount = 1, .pImageInfo = &ii[i],
                                      .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                              : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    int32_t size[2] = {(int32_t)rw, (int32_t)rh};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp16_io ? T.prep : T.prep8);
    rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.layout, 0, 6, w);
    vkCmdPushConstants(cb, T.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof size, size);
    vkCmdDispatch(cb, (rw + 7) / 8, (rh + 7) / 8, 1);
    for (int k = 0; k < 3; k++)
        barrier(cb, ours[k]->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_READ_BIT);
    int has_reactive = f->reactive.image != VK_NULL_HANDLE && f->reactive.format == VK_FORMAT_R8_UNORM &&
                       f->reactive.w >= rw && f->reactive.h >= rh;
    if (has_reactive) {
        barrier(cb, f->reactive.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
                VK_ACCESS_2_TRANSFER_READ_BIT);
        barrier(cb, T.reactive.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy rcp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {rw, rh, 1}};
        vkCmdCopyImage(cb, f->reactive.image, G, T.reactive.image, G, 1, &rcp);
        barrier(cb, T.reactive.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_READ_BIT);
    }
    barrier(cb, out_img->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    if (pt_fence) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base + 1);

    uint64_t now = kern_now_ns();
    float dt = T.last_ns && now > T.last_ns ? (float)((now - T.last_ns) / 1e6) : 16.7f;
    if (dt > 100) dt = 100;
    T.last_ns = now;
    int sharp = cfg_int("XC3_SCENE_SHARPNESS");
    if (sharp < 0) sharp = 0;
    if (sharp > 100) sharp = 100;
    uint32_t ffx_col_fmt = fp16_io ? FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT : FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    struct ffxDispatchDescUpscale d = {.header = {.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE}, .commandList = (void *)cb};
    d.color = res(col_img, ffx_col_fmt, T.rw, T.rh, 0);   // renderSize: the part in use
    d.depth = res(&T.depth, FFX_API_SURFACE_FORMAT_R32_FLOAT, T.rw, T.rh, 0);
    d.motionVectors = res(&T.motion, FFX_API_SURFACE_FORMAT_R16G16_FLOAT, T.rw, T.rh, 0);
    if (has_reactive) d.reactive = res(&T.reactive, FFX_API_SURFACE_FORMAT_R8_UNORM, T.rw, T.rh, 0);
    d.output = res(out_img, ffx_col_fmt, ow, oh, 1);
    d.jitterOffset.x = f->jitter[0], d.jitterOffset.y = f->jitter[1];
    d.motionVectorScale.x = (float)rw, d.motionVectorScale.y = (float)rh;
    d.renderSize.width = rw, d.renderSize.height = rh;
    d.upscaleSize.width = ow, d.upscaleSize.height = oh;
    d.enableSharpening = sharp > 0;
    d.sharpness = sharp / 100.0f;
    d.frameTimeDelta = dt;
    d.preExposure = 1.0f;
    d.reset = T.reset;
    d.cameraNear = f->near_z > 0 ? f->near_z : 0.1f;
    d.cameraFar = FLT_MAX; // what the backend expects with FFX_UPSCALE_ENABLE_DEPTH_INFINITE
    d.cameraFovAngleVertical = f->fov_y > 0 ? f->fov_y : 1.2f;
    d.viewSpaceToMetersFactor = 1.0f;
    if (knob("XC3_TUP_DEBUG_VIEW")) d.flags |= FFX_UPSCALE_FLAG_DRAW_DEBUG_VIEW;
    ffxReturnCode_t rc = FFX_API_RETURN_OK;
    int ok = 1, dlss_tagged = 0;
    if (knob("XC3_TUP_BYPASS")) {
        // test: our prepared colour, stretched, in place of FSR's output
        VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0}, {(int32_t)rw, (int32_t)rh, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0}, {(int32_t)ow, (int32_t)oh, 1}}};
        barrier(cb, col_img->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, XF,
                VK_ACCESS_2_TRANSFER_READ_BIT);
        barrier(cb, out_img->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, XF,
                VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdBlitImage(cb, col_img->image, G, out_img->image, G, 1, &bl, VK_FILTER_LINEAR);
        barrier(cb, out_img->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    } else if (mode == VK_TUP_FSR3) {
        rec_drain();   // the input pass is in the command buffer before the DLL records into it
        rc = T.dispatch(f->hdr ? &T.hdr_ctx : &T.ctx, &d.header);
        if (rc != FFX_API_RETURN_OK) {
            static int logged;
            if (!logged++) rt_log("vk: FSR 3%s: ffxDispatch failed (%u)", f->hdr ? " (HDR)" : "", rc);
            ok = 0;
        }
    } else {
        const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkFormat sl_fmt = fp16_io ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        VkSlImage ci = {col_img->image, col_img->view, sl_fmt, rw, rh, u, T.rw, T.rh},
                  di = {T.depth.image, T.depth.view, VK_FORMAT_R32_SFLOAT, rw, rh, u, T.rw, T.rh},
                  mi = {T.motion.image, T.motion.view, VK_FORMAT_R16G16_SFLOAT, rw, rh, u, T.rw, T.rh},
                  oi = {out_img->image, out_img->view, sl_fmt, ow, oh, u, 0, 0};
        rec_drain();   // as for FSR: Streamline records straight into the command buffer
        ok = dlss_tagged = vk_sl_evaluate(cb, vk_fg_frame(), &ci, &di, &mi, &oi, f->jitter, d.cameraNear,
                                          d.cameraFovAngleVertical, T.reset, f->hdr);
    }
    if (ok && vk_fg_mode() != VK_FG_OFF) {
        // Frame generation reads the same prepared depth and motion (vk_fg.c), recorded after the upscaler's reads.
        const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkSlImage di = {T.depth.image, T.depth.view, VK_FORMAT_R32_SFLOAT, rw, rh, u, T.rw, T.rh},
                  mi = {T.motion.image, T.motion.view, VK_FORMAT_R16G16_SFLOAT, rw, rh, u, T.rw, T.rh};
        rec_drain();
        vk_fg_inputs(cb, &di, &mi, f->jitter, d.cameraNear, d.cameraFovAngleVertical, T.reset, dt, dlss_tagged);
    }
    T.reset = 0;
    if (!ok) {
        if (!f->hdr) __atomic_store_n(&halton_off, 1, __ATOMIC_RELEASE);
        return 0;
    }
    if (pt_fence) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base + 2);
    if (f->hdr) {
        // Pre-DoF linear HDR cutscene path: keep result in T.out_fp16 for output-resolution DoF/Bloom/Tonemap.
        barrier(cb, T.out_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        barrier(cb, f->color.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
        if (has_reactive) barrier(cb, f->reactive.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, 0, ALL, 0);
        if (pt_fence) {
            TupPtRec *pr = malloc(sizeof *pr);
            if (pr) *pr = (TupPtRec){pt_base, 1, 0}, vk_completion_add(pt_fence, tup_pt_cb, pr);
        }
        T.frames++;
        if (T.logged_mode != mode) {
            T.logged_mode = mode;
            rt_log("vk: %s runs in linear HDR before cutscene post-effects, %ux%u to %ux%u", mode_name(mode), rw, rh, ow, oh);
        }
        return 1;
    }
    VkPipelineStageFlags2 out_src_stage = ALL;
    VkAccessFlags2 out_src_access = VK_ACCESS_2_MEMORY_WRITE_BIT;
    if (fp16_io) {
        // Output-resolution FP16 -> RGBA8 quantization with TPDF-IGN dithering.
        barrier(cb, T.out_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        VkDescriptorImageInfo dii[2] = {{T.sampler, T.out_fp16.view, G}, {VK_NULL_HANDLE, T.out.view, G}};
        VkWriteDescriptorSet dwd[2] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dii[0]},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dii[1]},
        };
        struct { int32_t w, h; uint32_t frame, enable; } dpc = {
            (int32_t)ow, (int32_t)oh, T.dither_frame, (uint32_t)(vk_tup_dither_on() != 0)};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.dith_pipe);
        rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.dith_layout, 0, 2, dwd);
        vkCmdPushConstants(cb, T.dith_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof dpc, &dpc);
        vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
        if (pt_fence) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base + 3);
        out_src_stage = CS;
        out_src_access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    }
    if (f->own_out) {   // the caller brings T.out into the frame (vk_tup_result)
        barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, out_src_stage, out_src_access, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT);
        game_out_fill(c, cb, &f->game_out, ow, oh);
    } else {
        barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, out_src_stage, out_src_access, XF,
                VK_ACCESS_2_TRANSFER_READ_BIT);
        barrier(cb, f->out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .extent = {ow, oh, 1}};
        vkCmdCopyImage(cb, T.out.image, G, f->out.image, G, 1, &cp);
        barrier(cb, f->out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
    if (pt_fence) {
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TP_PROF.pool, pt_base + (fp16_io ? 4 : 3));
        TupPtRec *pr = malloc(sizeof *pr);
        if (pr) *pr = (TupPtRec){pt_base, 0, (uint8_t)!fp16_io}, vk_completion_add(pt_fence, tup_pt_cb, pr);
    }
    // later passes that write the game's inputs wait for the input pass
    if (!use_fp16) barrier(cb, f->color.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    if (has_reactive) barrier(cb, f->reactive.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, 0, ALL, 0);
    if (vk_fg_mode() != VK_FG_OFF || vk_hdr_active()) hudless_keep(c, cb, vk_fg_frame(), ow, oh);
    T.frames++;
    if (T.logged_mode != mode) {
        T.logged_mode = mode;
        const char *u = cfg_value("XC3_UPSCALER");
        int asked_sl = !strcmp(u, "dlss");
        rt_log("vk: %s runs in place of the game's reconstruction, %ux%u to %ux%u%s", mode_name(mode), rw, rh, ow, oh,
               mode == VK_TUP_FSR3 && asked_sl ? " (DLSS and DLAA need Streamline, which only starts with the game)" : "");
    }
    return 1;
}

int vk_tup_hudless(uint64_t id, VkImage *img, uint32_t *w, uint32_t *h) {
    unsigned s = (unsigned)(id % HL_RING);
    if (HL.id[s] != id + 1 || !HL.img[s].image) return 0;
    *img = HL.img[s].image, *w = HL.w, *h = HL.h;
    return 1;
}

int vk_tup_result(VkTupImage *o) {
    if (!T.out.image) return 0;
    *o = (VkTupImage){T.out.image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, T.ow, T.oh};
    return 1;
}

// src into dst: exact 1:1 copy when sizes and formats match, linear blit otherwise.
void vk_tup_copy(VkCommandBuffer cb, const VkTupImage *src, const VkTupImage *dst) {
    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier(cb, src->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, dst->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    if (src->w == dst->w && src->h == dst->h && src->format == dst->format) {
        VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {src->w, src->h, 1}};
        vkCmdCopyImage(cb, src->image, G, dst->image, G, 1, &cp);
    } else {
        VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0}, {(int32_t)src->w, (int32_t)src->h, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0}, {(int32_t)dst->w, (int32_t)dst->h, 1}}};
        vkCmdBlitImage(cb, src->image, G, dst->image, G, 1, &bl, VK_FILTER_LINEAR);
    }
    barrier(cb, dst->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    barrier(cb, src->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, RW);
}

static int ensure_taa_images(VkCtx *c, uint32_t w, uint32_t h) {
    if (T.taa_meta.image && w <= T.taa_w && h <= T.taa_h) return 1;
    if (T.taa_meta.image) w = w > T.taa_w ? w : T.taa_w, h = h > T.taa_h ? h : T.taa_h;
    img_defer(&T.taa_meta), img_defer(&T.taa_mag);
    T.taa_w = T.taa_h = 0;
    if (!img_make(c, &T.taa_meta, VK_FORMAT_R8G8B8A8_UNORM, w, h) ||
        !img_make(c, &T.taa_mag, VK_FORMAT_R32_SFLOAT, w, h)) {
        img_free(c, &T.taa_meta), img_free(c, &T.taa_mag);
        return 0;
    }
    T.taa_w = w, T.taa_h = h;
    return 1;
}

int vk_tup_taa_bypass(VkCommandBuffer cb, const VkTupTaaBypass *b) {
    VkCtx *c = vk_ctx();
    if (!T.tried) init(c);
    if (!T.ok || !T.taa_pipe || vk_tup_mode() == VK_TUP_OFF) return 0;
    uint32_t w = b->hdr_in.w, h = b->hdr_in.h;
    if (!w || !h || b->t0_hist.w != w || b->t0_hist.h != h || b->t1_meta.w != w || b->t1_meta.h != h ||
        b->t2_mag.w != w || b->t2_mag.h != h || b->t3_hdr.w != w || b->t3_hdr.h != h ||
        b->depth.w < w || b->depth.h < h || b->motion.w < w || b->motion.h < h ||
        !ensure_taa_images(c, w, h))
        return 0;
    unsigned s = T.taa_slot++ % SLOTS;
    for (int k = 0; k < 2; k++)
        if (T.taa_view[s][k]) vkDestroyImageView(c->device, T.taa_view[s][k], NULL), T.taa_view[s][k] = VK_NULL_HANDLE;
    T.taa_view[s][0] = src_view(c, &b->depth, b->depth.format, VK_IMAGE_ASPECT_DEPTH_BIT);
    T.taa_view[s][1] = src_view(c, &b->motion, b->motion.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!T.taa_view[s][0] || !T.taa_view[s][1]) return 0;

    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

    // 1. Copy raw jittered HDR straight into t0 (history) and t3 (post-TAA HDR feeding exposure/DoF/bloom/tonemap).
    barrier(cb, b->hdr_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {w, h, 1}};
    if (b->t0_hist.image != b->hdr_in.image) {
        barrier(cb, b->t0_hist.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdCopyImage(cb, b->hdr_in.image, G, b->t0_hist.image, G, 1, &cp);
        barrier(cb, b->t0_hist.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    }
    if (b->t3_hdr.image != b->hdr_in.image && b->t3_hdr.image != b->t0_hist.image) {
        barrier(cb, b->t3_hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdCopyImage(cb, b->hdr_in.image, G, b->t3_hdr.image, G, 1, &cp);
        barrier(cb, b->t3_hdr.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    }

    // 2. Compute t1 (packed linear depth) and t2 (motion vector magnitude) matching prog 248 (3f1745e45fffae75).
    barrier(cb, b->depth.image, b->depth.aspect, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, b->motion.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, T.taa_meta.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL, RW, CS,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    barrier(cb, T.taa_mag.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL, RW, CS,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VkDescriptorImageInfo ii[4] = {{T.sampler, T.taa_view[s][0], G}, {T.sampler, T.taa_view[s][1], G},
                                   {VK_NULL_HANDLE, T.taa_meta.view, G}, {VK_NULL_HANDLE, T.taa_mag.view, G}};
    VkWriteDescriptorSet wd[4];
    for (uint32_t i = 0; i < 4; i++)
        wd[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1, .pImageInfo = &ii[i],
                                       .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    struct { int32_t w, h; float c5[3]; } pc = {(int32_t)w, (int32_t)h, {b->c5[0], b->c5[1], b->c5[2]}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.taa_pipe);
    rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.taa_layout, 0, 4, wd);
    vkCmdPushConstants(cb, T.taa_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

    barrier(cb, T.taa_meta.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, XF,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, T.taa_mag.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, XF,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, b->t1_meta.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    barrier(cb, b->t2_mag.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    vkCmdCopyImage(cb, T.taa_meta.image, G, b->t1_meta.image, G, 1, &cp);
    VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0}, {(int32_t)w, (int32_t)h, 1}},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0}, {(int32_t)w, (int32_t)h, 1}}};
    vkCmdBlitImage(cb, T.taa_mag.image, G, b->t2_mag.image, G, 1, &bl, VK_FILTER_NEAREST);

    barrier(cb, b->t1_meta.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    barrier(cb, b->t2_mag.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    barrier(cb, b->hdr_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, 0, ALL, 0);
    barrier(cb, b->depth.image, b->depth.aspect, G, G, CS, 0, ALL, 0);
    barrier(cb, b->motion.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    return 1;
}

static int ensure_tm_images(VkCtx *c, uint32_t w, uint32_t h) {
    if (T.tm_fp16.image && w <= T.tm_w && h <= T.tm_h) return 1;
    if (T.tm_fp16.image) w = w > T.tm_w ? w : T.tm_w, h = h > T.tm_h ? h : T.tm_h;
    img_defer(&T.tm_fp16), img_defer(&T.tm_sdr);
    T.tm_w = T.tm_h = 0;
    T.tm_for_img = VK_NULL_HANDLE;
    if (!img_make(c, &T.tm_fp16, VK_FORMAT_R16G16B16A16_SFLOAT, w, h) ||
        !img_make(c, &T.tm_sdr, VK_FORMAT_R8G8B8A8_UNORM, w, h)) {
        img_free(c, &T.tm_fp16), img_free(c, &T.tm_sdr);
        return 0;
    }
    T.tm_w = w, T.tm_h = h;
    return 1;
}

int vk_tup_tonemap(VkCommandBuffer cb, const VkTupTonemap *m) {
    VkCtx *c = vk_ctx();
    if (!T.tried) init(c);
    if (!T.ok || !T.tm_pipe || !T.lin_sampler || !vk_tup_dither_on()) return 0;
    uint32_t w = m->out.w, h = m->out.h;
    if (!w || !h || m->hdr_in.w != w || m->hdr_in.h != h || !ensure_tm_images(c, w, h)) return 0;
    unsigned s = T.tm_slot++ % SLOTS;
    for (int k = 0; k < 3; k++)
        if (T.tm_view[s][k]) vkDestroyImageView(c->device, T.tm_view[s][k], NULL), T.tm_view[s][k] = VK_NULL_HANDLE;
    T.tm_view[s][0] = src_view(c, &m->hdr_in, m->hdr_in.format, VK_IMAGE_ASPECT_COLOR_BIT);
    VkImageViewCreateInfo lvi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = m->lut_in.image,
                                 .viewType = VK_IMAGE_VIEW_TYPE_3D, .format = m->lut_in.format,
                                 .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &lvi, NULL, &T.tm_view[s][1]) != VK_SUCCESS) T.tm_view[s][1] = VK_NULL_HANDLE;
    T.tm_view[s][2] = src_view(c, &m->exp_in, m->exp_in.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!T.tm_view[s][0] || !T.tm_view[s][1] || !T.tm_view[s][2]) return 0;

    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

    barrier(cb, m->hdr_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, m->lut_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, m->exp_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, T.tm_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL, RW, CS,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    barrier(cb, T.tm_sdr.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL, RW, CS,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VkDescriptorImageInfo ii[5] = {{T.sampler, T.tm_view[s][0], G}, {T.lin_sampler, T.tm_view[s][1], G},
                                   {T.sampler, T.tm_view[s][2], G}, {VK_NULL_HANDLE, T.tm_fp16.view, G},
                                   {VK_NULL_HANDLE, T.tm_sdr.view, G}};
    VkWriteDescriptorSet wd[5];
    for (uint32_t i = 0; i < 5; i++)
        wd[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1, .pImageInfo = &ii[i],
                                       .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    struct { int32_t w, h; float gamma, lut_scale, lut_bias; uint32_t frame, flags; } pc = {
        (int32_t)w, (int32_t)h, m->gamma, m->lut_scale, m->lut_bias, T.dither_frame, 3u};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.tm_pipe);
    rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.tm_layout, 0, 5, wd);
    vkCmdPushConstants(cb, T.tm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

    barrier(cb, T.tm_sdr.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, XF,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, m->out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {w, h, 1}};
    vkCmdCopyImage(cb, T.tm_sdr.image, G, m->out.image, G, 1, &cp);
    barrier(cb, m->out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    barrier(cb, m->hdr_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    barrier(cb, m->lut_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    barrier(cb, m->exp_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);

    T.tm_for_img = m->out.image;
    T.tm_for_w = w;
    T.tm_for_h = h;
    return 1;
}

int vk_tup_cut_dof(VkCommandBuffer cb, const VkTupCutDof *d) {
    VkCtx *c = vk_ctx();
    if (!T.ok || !T.dof_pipe || !T.lin_sampler || !T.out_fp16.image || !T.ow || !T.oh ||
        !d->meta_in.image || !d->bokeh_in.image)
        return 0;
    int has_near = d->near_in.image != VK_NULL_HANDLE;
    int has_rat = d->rat_in.image != VK_NULL_HANDLE;
    unsigned s = T.dof_slot++ % SLOTS;
    for (int k = 0; k < 4; k++)
        if (T.dof_view[s][k]) vkDestroyImageView(c->device, T.dof_view[s][k], NULL), T.dof_view[s][k] = VK_NULL_HANDLE;
    T.dof_view[s][0] = src_view(c, &d->meta_in, d->meta_in.format, VK_IMAGE_ASPECT_COLOR_BIT);
    T.dof_view[s][1] = src_view(c, &d->bokeh_in, d->bokeh_in.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (has_near) T.dof_view[s][2] = src_view(c, &d->near_in, d->near_in.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (has_rat) T.dof_view[s][3] = src_view(c, &d->rat_in, d->rat_in.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!T.dof_view[s][0] || !T.dof_view[s][1] || (has_near && !T.dof_view[s][2]) || (has_rat && !T.dof_view[s][3]))
        return 0;

    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier(cb, d->meta_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, d->bokeh_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (has_near)
        barrier(cb, d->near_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (has_rat)
        barrier(cb, d->rat_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, T.out_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // meta_in (packed 24-bit linear depth) and rat_in (auto-focus texture) use nearest; bokeh and near CoC use linear.
    VkDescriptorImageInfo ii[5] = {{T.sampler, T.dof_view[s][0], G}, {T.lin_sampler, T.dof_view[s][1], G},
                                   {T.lin_sampler, has_near ? T.dof_view[s][2] : T.dof_view[s][0], G},
                                   {T.sampler, has_rat ? T.dof_view[s][3] : T.dof_view[s][0], G},
                                   {VK_NULL_HANDLE, T.out_fp16.view, G}};
    VkWriteDescriptorSet wd[5];
    for (uint32_t i = 0; i < 5; i++)
        wd[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1, .pImageInfo = &ii[i],
                                       .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    uint32_t flags = (d->thin_lens ? 1u : 0u) | (has_rat ? 2u : 0u) | (has_near ? 4u : 0u) |
                     (!d->thin_lens && d->c1[1] > 0.0f && d->dx > 0.0f && d->dy > 0.0f ? 8u : 0u);
    struct {
        int32_t w, h;
        float focus_far, inv_range, dof_strength, power;
        float dx, dy;
        float c1_x, c1_y, c1_z;
        uint32_t flags;
        float uv1_sb[4];
        float dofpam_x, dofpam_y, pad1, pad2;
    } pc = {
        (int32_t)T.ow, (int32_t)T.oh,
        d->focus_far, d->inv_range, d->dof_strength, d->power,
        d->dx, d->dy,
        d->c1[0], d->c1[1], d->c1[2], flags,
        {d->uv1_sb[0], d->uv1_sb[1], d->uv1_sb[2], d->uv1_sb[3]},
        d->dofpam_x, d->dofpam_y, 0.0f, 0.0f,
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.dof_pipe);
    rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.dof_layout, 0, 5, wd);
    vkCmdPushConstants(cb, T.dof_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (T.ow + 7) / 8, (T.oh + 7) / 8, 1);

    barrier(cb, T.out_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, d->meta_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    barrier(cb, d->bokeh_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    if (has_near) barrier(cb, d->near_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    if (has_rat) barrier(cb, d->rat_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    return 1;
}

int vk_tup_cut_bloom(VkCommandBuffer cb, const VkTupImage *bloom_in, const VkTupImage *glare_in, float scale) {
    VkCtx *c = vk_ctx();
    if (!T.ok || !T.bloom_pipe || !T.lin_sampler || !T.out_fp16.image || !T.ow || !T.oh || !bloom_in || !bloom_in->image)
        return 0;
    unsigned s = T.bloom_slot++ % SLOTS;
    for (int k = 0; k < 2; k++)
        if (T.bloom_view[s][k]) vkDestroyImageView(c->device, T.bloom_view[s][k], NULL), T.bloom_view[s][k] = VK_NULL_HANDLE;
    T.bloom_view[s][0] = src_view(c, bloom_in, bloom_in->format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!T.bloom_view[s][0]) return 0;
    int has_glare = glare_in && glare_in->image != VK_NULL_HANDLE;
    if (has_glare) {
        T.bloom_view[s][1] = src_view(c, glare_in, glare_in->format, VK_IMAGE_ASPECT_COLOR_BIT);
        if (!T.bloom_view[s][1]) return 0;
    }

    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier(cb, bloom_in->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (has_glare)
        barrier(cb, glare_in->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, T.out_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VkDescriptorImageInfo ii[3] = {{T.lin_sampler, T.bloom_view[s][0], G},
                                   {VK_NULL_HANDLE, T.out_fp16.view, G},
                                   {T.lin_sampler, has_glare ? T.bloom_view[s][1] : T.bloom_view[s][0], G}};
    VkWriteDescriptorSet wd[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii[1]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii[2]},
    };
    struct { int32_t w, h; float scale, glare_scale; } pc = {
        (int32_t)T.ow, (int32_t)T.oh, scale, has_glare ? 1.0f : 0.0f};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.bloom_pipe);
    rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.bloom_layout, 0, 3, wd);
    vkCmdPushConstants(cb, T.bloom_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (T.ow + 7) / 8, (T.oh + 7) / 8, 1);

    barrier(cb, T.out_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, bloom_in->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    if (has_glare) barrier(cb, glare_in->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    return 1;
}

int vk_tup_cut_tonemap(VkCommandBuffer cb, const VkTupTonemap *m) {
    VkCtx *c = vk_ctx();
    if (!T.ok || !T.tm_pipe || !T.lin_sampler || !T.out_fp16.image || !T.out.image || !T.color.view || !T.ow || !T.oh)
        return 0;
    unsigned s = T.tm_slot++ % SLOTS;
    for (int k = 0; k < 3; k++)
        if (T.tm_view[s][k]) vkDestroyImageView(c->device, T.tm_view[s][k], NULL), T.tm_view[s][k] = VK_NULL_HANDLE;
    VkImageViewCreateInfo lvi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = m->lut_in.image,
                                 .viewType = VK_IMAGE_VIEW_TYPE_3D, .format = m->lut_in.format,
                                 .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &lvi, NULL, &T.tm_view[s][1]) != VK_SUCCESS) T.tm_view[s][1] = VK_NULL_HANDLE;
    T.tm_view[s][2] = src_view(c, &m->exp_in, m->exp_in.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!T.tm_view[s][1] || !T.tm_view[s][2]) return 0;

    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

    barrier(cb, T.out_fp16.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, m->lut_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, m->exp_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, G, ALL, RW, CS,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // flags bit 0 = 0 (skip fp16_out write, so binding 3 is an unused valid RGBA16F storage view); bit 1 = dither.
    VkDescriptorImageInfo ii[5] = {{T.sampler, T.out_fp16.view, G}, {T.lin_sampler, T.tm_view[s][1], G},
                                   {T.sampler, T.tm_view[s][2], G}, {VK_NULL_HANDLE, T.color.view, G},
                                   {VK_NULL_HANDLE, T.out.view, G}};
    VkWriteDescriptorSet wd[5];
    for (uint32_t i = 0; i < 5; i++)
        wd[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1, .pImageInfo = &ii[i],
                                       .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    struct { int32_t w, h; float gamma, lut_scale, lut_bias; uint32_t frame, flags; } pc = {
        (int32_t)T.ow, (int32_t)T.oh, m->gamma, m->lut_scale, m->lut_bias, T.dither_frame,
        vk_tup_dither_on() ? 2u : 0u};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.tm_pipe);
    rec_push(T.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.tm_layout, 0, 5, wd);
    vkCmdPushConstants(cb, T.tm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (T.ow + 7) / 8, (T.oh + 7) / 8, 1);

    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ALL, RW);
    barrier(cb, m->lut_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    barrier(cb, m->exp_in.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, CS, 0, ALL, 0);
    return 1;
}

int vk_tup_cut_present(VkCommandBuffer cb, const VkTupImage *dst) {
    VkCtx *c = vk_ctx();
    if (!T.out.image || !dst || !dst->image || dst->w != T.ow || dst->h != T.oh) return 0;
    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, dst->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {T.ow, T.oh, 1}};
    vkCmdCopyImage(cb, T.out.image, G, dst->image, G, 1, &cp);
    barrier(cb, dst->image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
    barrier(cb, T.out.image, VK_IMAGE_ASPECT_COLOR_BIT, G, G, XF, 0, ALL, 0);
    if (vk_fg_mode() != VK_FG_OFF || vk_hdr_active()) hudless_keep(c, cb, vk_fg_frame(), T.ow, T.oh);
    return 1;
}

void vk_tup_frame_end(void) {
    T.tm_for_img = VK_NULL_HANDLE;
    T.dither_frame++;
}

void vk_tup_reset(void) { T.reset = 1; }

void vk_tup_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !T.tried) return;
    ctx_free(c);
    cmaa2_res_free(c);
    if (T.cm_a_pipe) vkDestroyPipeline(c->device, T.cm_a_pipe, NULL);
    if (T.cm_a_layout) vkDestroyPipelineLayout(c->device, T.cm_a_layout, NULL);
    if (T.cm_a_dsl) vkDestroyDescriptorSetLayout(c->device, T.cm_a_dsl, NULL);
    if (T.cm_p_pipe) vkDestroyPipeline(c->device, T.cm_p_pipe, NULL);
    if (T.cm_p_layout) vkDestroyPipelineLayout(c->device, T.cm_p_layout, NULL);
    if (T.cm_p_dsl) vkDestroyDescriptorSetLayout(c->device, T.cm_p_dsl, NULL);
    if (T.cm_e_pipe) vkDestroyPipeline(c->device, T.cm_e_pipe, NULL);
    if (T.cm_e_layout) vkDestroyPipelineLayout(c->device, T.cm_e_layout, NULL);
    if (T.cm_e_dsl) vkDestroyDescriptorSetLayout(c->device, T.cm_e_dsl, NULL);
    img_free(c, &T.taa_meta), img_free(c, &T.taa_mag);
    img_free(c, &T.tm_fp16), img_free(c, &T.tm_sdr);
    for (int i = 0; i < HL_RING; i++) img_free(c, &HL.img[i]);
    memset(&HL, 0, sizeof HL);
    for (int s = 0; s < SLOTS; s++) {
        for (int k = 0; k < 3; k++)
            if (T.src_view[s][k]) vkDestroyImageView(c->device, T.src_view[s][k], NULL);
        for (int k = 0; k < 2; k++)
            if (T.taa_view[s][k]) vkDestroyImageView(c->device, T.taa_view[s][k], NULL);
        for (int k = 0; k < 4; k++)
            if (T.dof_view[s][k]) vkDestroyImageView(c->device, T.dof_view[s][k], NULL);
        for (int k = 0; k < 2; k++)
            if (T.bloom_view[s][k]) vkDestroyImageView(c->device, T.bloom_view[s][k], NULL);
        for (int k = 0; k < 3; k++)
            if (T.tm_view[s][k]) vkDestroyImageView(c->device, T.tm_view[s][k], NULL);
    }
    if (T.bloom_pipe) vkDestroyPipeline(c->device, T.bloom_pipe, NULL);
    if (T.bloom_layout) vkDestroyPipelineLayout(c->device, T.bloom_layout, NULL);
    if (T.bloom_dsl) vkDestroyDescriptorSetLayout(c->device, T.bloom_dsl, NULL);
    if (T.dof_pipe) vkDestroyPipeline(c->device, T.dof_pipe, NULL);
    if (T.dof_layout) vkDestroyPipelineLayout(c->device, T.dof_layout, NULL);
    if (T.dof_dsl) vkDestroyDescriptorSetLayout(c->device, T.dof_dsl, NULL);
    if (T.tm_pipe) vkDestroyPipeline(c->device, T.tm_pipe, NULL);
    if (T.tm_layout) vkDestroyPipelineLayout(c->device, T.tm_layout, NULL);
    if (T.tm_dsl) vkDestroyDescriptorSetLayout(c->device, T.tm_dsl, NULL);
    if (T.dith_pipe) vkDestroyPipeline(c->device, T.dith_pipe, NULL);
    if (T.dith_layout) vkDestroyPipelineLayout(c->device, T.dith_layout, NULL);
    if (T.dith_dsl) vkDestroyDescriptorSetLayout(c->device, T.dith_dsl, NULL);
    if (T.taa_pipe) vkDestroyPipeline(c->device, T.taa_pipe, NULL);
    if (T.taa_layout) vkDestroyPipelineLayout(c->device, T.taa_layout, NULL);
    if (T.taa_dsl) vkDestroyDescriptorSetLayout(c->device, T.taa_dsl, NULL);
    if (T.prep8) vkDestroyPipeline(c->device, T.prep8, NULL);
    if (T.prep) vkDestroyPipeline(c->device, T.prep, NULL);
    if (T.lin_sampler) vkDestroySampler(c->device, T.lin_sampler, NULL);
    if (T.sampler) vkDestroySampler(c->device, T.sampler, NULL);
    if (T.layout) vkDestroyPipelineLayout(c->device, T.layout, NULL);
    if (T.dsl) vkDestroyDescriptorSetLayout(c->device, T.dsl, NULL);
    if (TP_PROF.pool) vkDestroyQueryPool(c->device, TP_PROF.pool, NULL), TP_PROF.pool = VK_NULL_HANDLE, TP_PROF.on = -1;
    memset(&T, 0, sizeof T);
    __atomic_store_n(&halton_off, 0, __ATOMIC_RELEASE);
}

// ---- gameplay Halton(2,3) camera jitter (patch set tup_jitter, XC3_TUP_HALTON)
#define TUP_JITTER_HOOK 0xf30   // patch page offset of tup_jitter_hook (patches-upd.txt, @call:f30)

static float halton_seq(uint32_t i, uint32_t base) {
    float f = 1.0f, r = 0.0f;
    while (i > 0) {
        f /= (float)base;
        r += f * (float)(i % base);
        i /= base;
    }
    return r;
}

static void tup_jitter_hook(Cpu *c) {
    if (c->x[20] != 0) return;   // main 3D view only
    uint64_t scene_cfg = c->x[23];
    uint64_t view = c->x[9];
    if (!scene_cfg || !view) return;
    // Only override gameplay 2x2 TUP mode (scene_cfg + 0x20b0 != 0); cutscenes already use XC3's Halton(2,3) table.
    if (!*(const uint8_t *)(uintptr_t)(scene_cfg + 0x20b0)) return;
    uint32_t rw = *(const uint32_t *)(uintptr_t)(view + 0x34);
    uint32_t rh = *(const uint32_t *)(uintptr_t)(view + 0x38);
    if (rw >= 64 && rh >= 64) res_note_scene(rw, rh);
    int mode = vk_tup_mode();
    if (mode == VK_TUP_OFF || __atomic_load_n(&halton_off, __ATOMIC_ACQUIRE)) return;
    if (mode == VK_TUP_CMAA2) {
        c->v[0] = 0;
        c->v[1] = 0;
        return;
    }
    if (rw < 320 || rh < 180) return;
    unsigned out[2], scene[2];
    res_sizes(out, scene);
    // AMD FSR 3 / NVIDIA DLSS standard phase count: ceil(8 * (out_w / rw)^2), clamped to [8, 64].
    float ratio = out[0] > rw ? (float)out[0] / (float)rw : 1.0f;
    uint32_t phases = (uint32_t)ceilf(8.0f * ratio * ratio);
    if (phases < 8) phases = 8;
    if (phases > 64) phases = 64;

    static uint32_t idx;
    uint32_t phase = idx % phases;
    idx = (phase + 1) % phases;

    float jx = halton_seq(phase + 1, 2) - 0.5f;
    float jy = halton_seq(phase + 1, 3) - 0.5f;
    uint32_t bx, by;
    memcpy(&bx, &jx, 4);
    memcpy(&by, &jy, 4);
    c->v[0] = bx;
    c->v[1] = by;

    static unsigned logged;
    if (!logged++ || (cfg_get("XC3_TUP_DEBUG") && logged <= 16))
        rt_log("vk: temporal upscale: Halton(2,3) gameplay jitter phase %u/%u (%.4f, %.4f) for %ux%u -> %ux%u (view %u)",
               phase, phases, jx, jy, rw, rh, out[0], out[1], (unsigned)c->x[20]);
}

void vk_tup_jitter_init(void) {
    if (!rt_patch_enabled(rt_patch_set("tup_jitter"))) return;
    rt_register_host((uint64_t)(uintptr_t)rt_patch_page() + TUP_JITTER_HOOK, tup_jitter_hook);
}

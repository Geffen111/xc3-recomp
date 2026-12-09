// Game resolution: the size the game composes its frame in, above or beside the shipped 1920x1080 (2560x1440,
// 3840x2160, 21:9 3440x1440). The game does the rendering itself, as with the community resolution mods for 1.0.1 by
// Fl4sh_ (github.com/Fl4sh9174/Switch-Emulator-Ultrawide-FPS-Mods), which this follows.
//
// The game reads its frame size from a table in its read-only data, main+0x14dfd8c in 2.2.1 (1.0.0 +0x119ec0c):
// two sizes, shipped {1920, 1080, 1280, 720}. Its users load it through GOT entries (2.2.1 main+0x1b65858, +0x1b65860,
// +0x1b65938; read at main+0xea77a0, +0xed5a64, +0xf64b6c and others) and take the frame size and the aspect ratio
// from it, so a wider table widens the 3D view as well. The second size is the one the game draws its picture and
// interface in, docked too: shipped, the present gets 1280x720 frames, and with the first size alone made 2560x1080
// the picture fills only the top left 1280x540 of a 2560x1080 frame. res_init writes the table once the modules are
// loaded, before the game runs, with XC3_OUTPUT_RES = <w>x<h> (default 1920x1080) as both sizes, so the default is a
// whole 1920x1080 picture where the Switch draws 1280x720.
//
// One more site reads the table: main+0x9ccce0 sizes two buffers from a width it loads (main+0x9cccec) and the table's
// docked height (main+0x9ccd00). The mods replace both loads with sizes of their own that differ per mod (1280x720 at
// 3840x2160, 1920x1080 at 2560x1440, none at 5160x2160). The patch set "resbuf" (recomp/patches-upd.txt) loads them
// from the patch page's +0x50 and +0x54 instead: XC3_RES_BUFFER = <w>x<h> switches it on, unset keeps the game's.
//
// XC3_RENDER_SCALE sets the share of the game resolution the 3D scene draws in. The game has a scaled-scene path that
// play never uses: the patch set "scene" (recomp/patches-upd.txt) turns it on with both factors from the patch page's
// +0x58 and +0x5c, and the game draws the scene in that part of its full-size targets. Above 100%, the targets
// themselves grow at boot and the scene draws at their full size. The present scales the completed picture to the
// window, so the interface is supersampled along with the scene.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "layout.h"
#include "platform/platform.h"

#define BASE_W 1920
#define BASE_H 1080
#define MAX_W 7680
#define MAX_H 4320
#define MAX_SCALE 200
// Where each version keeps the table; res_init takes the one that holds the shipped sizes.
static const uint64_t TABLES[] = {0x14dfd8c /* 2.2.1 */, 0x119ec0c /* 1.0.0 */};

static struct {
    int decided;
    unsigned base_w, base_h;
    unsigned ow, oh;   // output (docked)
    int on;            // res_init wrote the table
    int scale;         // XC3_RENDER_SCALE in percent, 0 for the game's own
    int supersample;   // target size as a percentage of the requested game output, fixed at boot
    int live_scale;    // the last scene scale requested within the current targets
} R;
static uint64_t observed_scene;

static int parse(const char *s, unsigned *w, unsigned *h) {
    char tail;
    return s && sscanf(s, "%ux%u%c", w, h, &tail) == 2 && *w >= 640 && *h >= 360 && *w <= MAX_W && *h <= MAX_H;
}

static int parse_render_scale(int log_bad) {
    const char *s = cfg_value("XC3_RENDER_SCALE");
    long pct = strtol(s, NULL, 10);
    if (pct >= 25) return pct > MAX_SCALE ? MAX_SCALE : (int)pct;
    if (log_bad && s && strcmp(s, "game"))
        rt_log("resolution: XC3_RENDER_SCALE=%s is not game or a percentage from 25; the game's own", s);
    return 0;
}

static void configured_output(unsigned *w, unsigned *h, int log_bad) {
    const char *o = cfg_value("XC3_OUTPUT_RES");
    if (parse(o, w, h)) {
        *w &= ~3u;
        *h &= ~3u;
    } else {
        *w = BASE_W;
        *h = BASE_H;
        if (log_bad)
            rt_log("resolution: XC3_OUTPUT_RES=%s is not <width>x<height> in 640x360..7680x4320; 1920x1080", o);
    }
}

static int supersample_limit(unsigned w, unsigned h) {
    unsigned x = MAX_W * 100 / w, y = MAX_H * 100 / h;
    unsigned limit = x < y ? x : y;
    return limit < MAX_SCALE ? (int)limit : MAX_SCALE;
}

int res_render_scale_limit(void) {
    unsigned w, h;
    configured_output(&w, &h, 0);
    return supersample_limit(w, h);
}

static void decide(void) {
    if (R.decided) return;
    R.decided = 1;
    unsigned w, h;
    configured_output(&w, &h, 1);
    R.base_w = w, R.base_h = h;
    int pct = parse_render_scale(1), limit = supersample_limit(w, h);
    R.supersample = pct <= 100 ? 100 : pct < limit ? pct : limit;
    R.live_scale = pct > 100 ? 100 : pct;
    R.ow = (w * (unsigned)R.supersample / 100) & ~3u;
    R.oh = (h * (unsigned)R.supersample / 100) & ~3u;
    if (R.supersample > 100)
        rt_log("resolution: supersampling at %d %% (%ux%u game output from %ux%u)", R.supersample, R.ow, R.oh, w, h);
    if (pct > 100 && pct > limit)
        rt_log("resolution: supersampling capped at %d %% for a %ux%u output", limit, w, h);
}

// The scene's size at the fixed scale, rounded to multiples of 4. Raw TSSAO (sh_fe9492b01dfcde0f) gathers from the
// half-size linear depth (W/2 x H/2) at quarter size (W/4 x H/4) with hardcoded 2x bilinear weights; when W or H is
// not a multiple of 4 (e.g. 1440x810 at 75% of 1080p -> 720x405 vs 360x202), gather coordinates drift past mid-screen
// and shift neighbor depth samples by a full texel, painting black AO splotches across flat ground.
static void scene_dims(unsigned ow, unsigned oh, int scale, unsigned *sw, unsigned *sh) {
    if (!scale || scale >= 100) { *sw = ow, *sh = oh; return; }
    double f = scale / 100.0;
    unsigned w = ((unsigned)(ow * f) + 2u) & ~3u;
    unsigned h = ((unsigned)(oh * f) + 2u) & ~3u;
    if (w < 4) w = 4;
    if (h < 4) h = 4;
    if (w > ow) w = ow & ~3u;
    if (h > oh) h = oh & ~3u;
    *sw = w, *sh = h;
}

static int resolve_scene_scale(void) {
    if (R.supersample > 100 || (!R.live_scale && !strcmp(cfg_value("XC3_UPSCALER"), "cmaa2"))) return 100;
    return R.live_scale;
}

static void apply_scene_scale(int scale, int live) {
    int set = rt_patch_set("scene");
    uint8_t *page = rt_patch_page();
    if (set < 0 || !page) {
        if (!live && scale) rt_log("resolution: this build has no 3D render scale; the whole scene");
        __atomic_store_n(&R.scale, 0, __ATOMIC_RELEASE);
        return;
    }
    unsigned sw, sh;
    scene_dims(R.ow, R.oh, scale, &sw, &sh);
    // +0.5 before dividing so the game's truncating (int)(frame * factor) at main+0xed5b54 lands on exact sw, sh.
    float f[2] = {sw == R.ow ? 1.0f : (sw + 0.5f) / (float)R.ow,
                  sh == R.oh ? 1.0f : (sh + 0.5f) / (float)R.oh};
    uint64_t packed;
    memcpy(&packed, f, sizeof packed);
    __atomic_store_n((uint64_t *)(page + 0x58), packed, __ATOMIC_RELEASE);
    rt_patch_switch(set, scale > 0);
    __atomic_store_n(&R.scale, scale, __ATOMIC_RELEASE);
    if (live) {
        if (scale) rt_log("resolution: 3D render scale %d %% (%ux%u, live)", scale, sw, sh);
        else rt_log("resolution: 3D render scale game (live)");
    } else if (scale) {
        rt_log("resolution: 3D render scale %d %% (%ux%u)", scale, sw, sh);
    }
}

// Switches the scaled scene on for an explicit scale or CMAA2; "game" leaves it off for the other modes.
static void scene_scale(void) {
    apply_scene_scale(resolve_scene_scale(), 0);
}

void res_scene_sync(void) {
    if (!R.decided) return;
    int pct = parse_render_scale(0);
    if (pct <= 100 && R.supersample == 100) R.live_scale = pct;
    int want = resolve_scene_scale();
    int cur = __atomic_load_n(&R.scale, __ATOMIC_ACQUIRE);
    if (want == cur) return;
    apply_scene_scale(want, 1);
}

int res_scene_on(void) { return __atomic_load_n(&R.scale, __ATOMIC_ACQUIRE) > 0; }

int res_scene_whole(void) { return __atomic_load_n(&R.scale, __ATOMIC_ACQUIRE) >= 100; }

int res_render_scale(void) { return R.supersample > 100 ? R.supersample : __atomic_load_n(&R.scale, __ATOMIC_ACQUIRE); }

int res_render_scale_pending(void) {
    int pct = parse_render_scale(0), limit = res_render_scale_limit();
    int wanted = pct <= 100 ? 100 : pct < limit ? pct : limit;
    return wanted != R.supersample;
}

int res_output_pending(void) {
    unsigned w, h;
    configured_output(&w, &h, 0);
    return w != R.base_w || h != R.base_h;
}

// World positions projected for the narrowed interface (patches-upd.txt, uifit) spread by the inverse of res_ui_fit, so
// talk bubbles and markers stay on what they mark in the wider 3D view.
static void ui_fit_init(void) {
    int set = rt_patch_set("uifit");
    uint8_t *page = rt_patch_page();
    float k = res_ui_fit(), f = 1 / k;
    if (k < 1) rt_log("resolution: interface fit %.3f (ui_fit = 0 stretches it)", k);
    if (set < 0 || !page) return;
    memcpy(page + 0x68, &f, sizeof f);
    rt_patch_switch(set, k < 1);
}

// The layout manager's canvas (patches-upd.txt, canvas): the shipped 1280x720 of the table's second size, which every
// layout is made for, whatever size res_init writes there. Without it a speech bubble placed at a world position lands
// off the screen above 1280x720.
static void ui_canvas_init(void) {
    int set = rt_patch_set("canvas");
    uint8_t *page = rt_patch_page();
    if (set < 0 || !page) return;
    uint32_t canvas[2] = {1280, 720};
    memcpy(page + 0x60, canvas, sizeof canvas);
}

// TotK Recomp grows the texture heap through its HeapDef table; XC3 has no such table, and the 1.0.1 mods run at
// 3840x2160 without a bigger heap.
uint64_t res_heap_extra_kib(void) { return 0; }
uint64_t res_heap_extra_bytes(void) { return 0; }
int res_heapdef_build(const void *in, size_t n, void **out, size_t *out_n) {
    (void)in, (void)n, (void)out_n;
    *out = NULL;
    return 0;
}
void res_heapdef_served(void) {}

void res_init(void) {
    decide();
    scene_scale();
    ui_canvas_init();   // the shipped canvas is right whatever the table holds
    rt_patch_switch(rt_patch_set("uifit"), 0);   // ui_fit_init turns it on once the resolution is in place
    uint64_t table_at = 0;
    for (size_t i = 0; i < sizeof TABLES / sizeof *TABLES && !table_at; i++) {
        uint32_t table[4];
        if (plat_mem_read(MOD_MAIN_BASE + TABLES[i], table, sizeof table) && table[0] == BASE_W && table[1] == BASE_H &&
            table[2] == 1280 && table[3] == 720)
            table_at = MOD_MAIN_BASE + TABLES[i];
    }
    if (!table_at) {
        rt_log("resolution: no {1920, 1080, 1280, 720} at a known place in main; the game keeps its own resolution");
        return;
    }
    unsigned bw, bh;
    int resbuf = rt_patch_set("resbuf");
    uint8_t *page = rt_patch_page();
    // patches.c switched the set on for any value but 0; only a size keeps it on.
    if (resbuf >= 0 && page && parse(cfg_get("XC3_RES_BUFFER"), &bw, &bh)) {
        uint32_t v[2] = {bw, bh};
        memcpy(page + 0x50, v, sizeof v);
        rt_patch_switch(resbuf, 1);
        rt_log("resolution: the buffers of main+0x9ccce0 at %ux%u", bw, bh);
    } else if (resbuf >= 0) {
        rt_patch_switch(resbuf, 0);
    }
    uint32_t want[4] = {R.ow, R.oh, R.ow, R.oh};
    uint64_t page_at = table_at & ~0xfffull;
    if (!plat_mem_protect(page_at, 0x1000, PLAT_PROT_RW)) {
        rt_log("resolution: main+%#llx cannot be made writable; the game keeps its own resolution",
               (unsigned long long)(table_at - MOD_MAIN_BASE));
        return;
    }
    memcpy((void *)(uintptr_t)table_at, want, sizeof want);
    plat_mem_protect(page_at, 0x1000, PLAT_PROT_READ);
    R.on = 1;
    rt_log("resolution: %ux%u", R.ow, R.oh);
    ui_fit_init();
}

// The scene's size at the fixed scale, rounded to multiples of 4 (scene_dims).
void res_sizes(unsigned out[2], unsigned scene[2]) {
    decide();
    out[0] = R.on ? R.ow : BASE_W, out[1] = R.on ? R.oh : BASE_H;
    scene_dims(out[0], out[1], __atomic_load_n(&R.scale, __ATOMIC_ACQUIRE), &scene[0], &scene[1]);
}

void res_note_scene(unsigned w, unsigned h) {
    __atomic_store_n(&observed_scene, (uint64_t)h << 32 | w, __ATOMIC_RELAXED);
}

void res_render_dimensions(unsigned scene[2]) {
    if (res_scene_on()) {
        unsigned out[2];
        res_sizes(out, scene);
    } else {
        uint64_t wh = __atomic_load_n(&observed_scene, __ATOMIC_RELAXED);
        scene[0] = (uint32_t)wh, scene[1] = (uint32_t)(wh >> 32);
    }
}

// The interface's horizontal scale on a frame wider than the game's 16:9 canvas (nvn_api_cmd.c ui_fit), 1 otherwise:
// 16:9 divided by the frame's aspect, 0.744 at 3440x1440 and 0.5 at 5120x1440. ui_fit = 0 (XC3_UI_FIT) keeps the
// stretched interface. At 16:9 and narrower nothing changes: the fit and the uifit patch set stay off.
float res_ui_fit(void) {
    static float k = -1;
    if (k < 0) {
        float wide = 16.0f / 9 * R.oh / R.ow;
        k = (!R.on || !cfg_bool("XC3_UI_FIT") || wide >= 1) ? 1 : wide;
    }
    return k;
}

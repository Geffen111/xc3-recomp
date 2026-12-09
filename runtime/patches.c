// Code patch sets (recomp/patches.py, gen.py --patches). The generator lifts both the original and the replacement
// instructions of every patched site, and rt_patch_on[set] picks one when the site runs, so a set is switched at start
// without touching code, and also while the game runs (rt_patch_switch: the frame-limit setting of the menu). The sets,
// their environment switches and defaults, and the patch page come from the generated patches.h; without it (C
// generated without --patches) there are no sets and every site runs the original.
//
// The patch page is the first 4 KiB page after main's image, inside the module window memory.c reserved: replacement
// code reaches it with one adrp, as MacNativeGames' data page after main (games/totk/runtime/game_patches.c). Its
// layout belongs to the sets that use it (frame_rate.c: +0 the 30 Hz ratio, +4 the frame step in seconds, +8 the
// step in 60 Hz ticks).
// Probe modes never call rt_patches_init: every set stays off.
#include "cfg.h"
#include "cpu.h"
#include "platform/platform.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host.h"

#if __has_include("patches.h")
#include "patches.h"
#endif
#ifndef RT_PATCH_COUNT
#define RT_PATCH_COUNT 0
#endif

uint8_t rt_patch_on[RT_PATCH_COUNT > 0 ? RT_PATCH_COUNT : 1];   // read by the generated C at every patched site

#if RT_PATCH_COUNT
static const struct { const char *name, *env; int on; } sets[] = {
#define X(i, n, e, d) {#n, e, d},
    RT_PATCH_SETS(X)
#undef X
};
static void *page;
#endif

#if RT_PATCH_COUNT
#define GRASS_SYNC_HOOK    0xf40u
#define MEM_OOM_HOOK       0xf50u
#define POP_BUDGET_HOOK    0xf60u
#define CONTACT_POOL_HOOK  0xf70u
#define POP_REG_HOOK       0xf90u
static volatile uint32_t grass_gen;

// The guest skips optional contact tracking when its actor predicate returns false. Use
// that exit before it allocates a node if the free list is empty. Reusing the last
// allocated entry here would link one node into the active list twice.
static void contact_pool_hook(Cpu *c) {
    if (!rt_call(c, 0x700001ca54ull, 0)) return;
    int32_t free_count = *(const int32_t *)(uintptr_t)(c->x[19] + 0x3544);
    static unsigned exhausted;
    if (free_count <= 0) {
        if (++exhausted <= 8)
            rt_log("patches: physics contact pool exhausted, skipping optional contact (capacity 2048)");
        c->x[0] = 0;
    }
}

enum { POP_SLOTS = 254 };

// Hook at main+0xbd13b8 (PopBudgetManager::registerSpawner, after ldr x8, [x0, #0x5188]):
// when all 254 spawner slots are occupied, evict the farthest idle spawner (zero spawned actors)
// if it is strictly farther than the incoming spawner. Active groups keep their handles.
static void pop_reg_hook(Cpu *c) {
    if (c->x[8] != 0) return;
    uint64_t mgr = c->x[0], info = c->x[1];
    if (!mgr || !info) return;
    float ppos[3] = {0}, ipos[3] = {0};
    if (!plat_mem_read(mgr + 0x51a0, ppos, sizeof ppos)) return;
    if (ppos[0] == 0.0f && ppos[1] == 0.0f && ppos[2] == 0.0f) {
        static int warned_zero;
        if (!warned_zero) {
            warned_zero = 1;
            rt_log("patches: pop_reg_hook: table full before player_pos init");
        }
        return;
    }
    if (!plat_mem_read(info, ipos, sizeof ipos)) return;
    uint8_t type = 0;
    if (!plat_mem_read(info + 0x11, &type, 1)) return;
    float new_score = 0.0f;
    if (type != 5) {
        float dx = ipos[0] - ppos[0], dy = ipos[1] - ppos[1], dz = ipos[2] - ppos[2];
        float w = 1.0f;
        if (type < 16) plat_mem_read(0x70014df294ull + (uint64_t)type * 4, &w, 4);
        new_score = (dx * dx + dy * dy + dz * dz) * w;
    }
    uint64_t active_cnt = 0;
    if (!plat_mem_read(mgr + 0x5080, &active_cnt, 8) || active_cnt == 0 || active_cnt > POP_SLOTS) return;
    uint8_t order[POP_SLOTS];
    if (!plat_mem_read(mgr + 0x4f80, order, (size_t)active_cnt)) return;
    for (uint64_t k = 0; k < active_cnt; k++) {
        uint8_t slot = order[k];
        if (slot >= POP_SLOTS) continue;
        uint64_t entry = mgr + (uint64_t)slot * 0x50;
        float escore = 0.0f;
        if (!plat_mem_read(entry + 0x44, &escore, 4)) continue;
        if (!(escore > new_score)) break; // sorted_order is descending by score
        uint8_t act = 1, allow = 1, dis = 1;
        uint64_t vbeg = 0, vend = 1;
        if (!plat_mem_read(entry + 0x48, &act, 1) || !plat_mem_read(entry + 0x4c, &allow, 1) ||
            !plat_mem_read(entry + 0x4d, &dis, 1) || !plat_mem_read(entry + 0x50, &vbeg, 8) ||
            !plat_mem_read(entry + 0x58, &vend, 8)) continue;
        if (act != 0 || allow != 0 || dis != 0 || vbeg != vend) continue;
        if (!plat_mem_readable(entry + 0x40, 0x10) || !plat_mem_readable(mgr + 0x4f80, 0x210)) return;
        *(uint32_t *)(uintptr_t)(entry + 0x40) = 0xffffffu;
        // Registration only replaces position, key and score. Clear the previous
        // owner's age and retirement flags, as the guest's recycle path does.
        memset((void *)(uintptr_t)(entry + 0x48), 0, 7);
        uint8_t *ord_mem = (uint8_t *)(uintptr_t)(mgr + 0x4f80);
        if (k + 1 < active_cnt) memmove(ord_mem + k, ord_mem + k + 1, (size_t)(active_cnt - 1 - k));
        *(uint64_t *)(uintptr_t)(mgr + 0x5080) = active_cnt - 1;
        *(uint8_t *)(uintptr_t)(mgr + 0x5088) = slot;
        *(uint64_t *)(uintptr_t)(mgr + 0x5188) = 1;
        c->x[8] = 1;
        return;
    }
}

// Hook at main+0x1289ed4 (ml::MemManager::alloc OOM path): log any guest heap exhaustion instead of failing silently.
static void mem_oom_hook(Cpu *c) {
    static unsigned count;
    unsigned n = __atomic_add_fetch(&count, 1, __ATOMIC_RELAXED);
    if (n <= 16) {
        uint64_t desc = c->x[24], req = c->x[22], tag_ea = c->x[20];
        char tag[64] = "";
        if (tag_ea && plat_mem_read(tag_ea, tag, sizeof tag - 1)) tag[sizeof tag - 1] = 0;
        rt_log("patches: guest heap OOM #%u (desc %#llx, req %llu bytes, tag %.48s)",
               n, (unsigned long long)desc, (unsigned long long)req, tag[0] ? tag : "?");
    }
}

// Hook at main+0xbd12f4 (PopBudgetManager::update): clamp w10 >= w23 so lowering XC3_ENEMY_DISTANCE
// live cannot underflow w11 = w10 - w23 at main+0xbd1300.
static void pop_budget_hook(Cpu *c) {
    uint32_t enemies = (uint32_t)c->x[23];
    uint32_t budget = (uint32_t)c->x[10];
    if (budget < enemies) c->x[10] = enemies;
}

// Hook at main+0xf06adc (f_7000f06aa0): when XC3_GRASS_DISTANCE changes live, invalidate each dynamic grass layer's
// cached player cell position (*(mgr + 0xc0)) and force the rebuild-all-layers path (x1 |= 1) so dense foliage
// carpets (e.g. Millick Meadows) extend or shrink immediately without waiting for the player to cross a cell boundary.
static void grass_sync_hook(Cpu *c) {
    static uint32_t seen;
    uint32_t g = __atomic_load_n(&grass_gen, __ATOMIC_ACQUIRE);
    if (g == seen) return;
    seen = g;
    uint64_t mgr = c->x[21];
    if (!mgr) return;
    uint64_t tbl = 0, prev = 0;
    if (!plat_mem_read(mgr, &tbl, 8) || !tbl) return;
    uint32_t n = 0;
    if (!plat_mem_read(tbl, &n, 4) || !n || n > 64) return;
    if (!plat_mem_read(mgr + 0xc0, &prev, 8) || !prev) return;
    const float sentinel = -999999.0f;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t ea = prev + (uint64_t)i * 16;
        if (plat_mem_readable(ea, 16)) *(float *)(uintptr_t)ea = sentinel;
    }
    c->x[1] |= 1;
}

static void apply_draw_dist(int log_change) {
    int dd_set = rt_patch_set("draw_dist");
    if (dd_set < 0 || !page) return;
    float d = (float)cfg_double("XC3_DRAW_DISTANCE");
    float e = (float)cfg_double("XC3_ENEMY_DISTANCE");
    float g = (float)cfg_double("XC3_GRASS_DISTANCE");
    if (!(d >= 0.5f)) d = 0.5f;
    if (d > 10.0f) d = 10.0f;
    if (!(e >= 0.5f)) e = 0.5f;
    if (e > 3.0f) e = 3.0f;
    if (!(g >= 0.5f)) g = 0.5f;
    if (g > 10.0f) g = 10.0f;
    float dg = g;
    float vals[4] = {1.0f / (d * d), d, g, dg};
    uint32_t *dst = (uint32_t *)((uint8_t *)page + 0x80);
    for (int i = 0; i < 4; i++) {
        uint32_t bits;
        memcpy(&bits, &vals[i], 4);
        __atomic_store_n(&dst[i], bits, __ATOMIC_RELAXED);
    }
    uint32_t enemy_budget = e > 1.0f ? (uint32_t)(70.0f * e + 0.5f) : 70u;
    __atomic_store_n((uint32_t *)((uint8_t *)page + 0xa0), enemy_budget, __ATOMIC_RELAXED);
    float svals[2] = {1.0f / (e * e), 1.0f / e};
    uint32_t *sdst = (uint32_t *)((uint8_t *)page + 0xa4);
    for (int i = 0; i < 2; i++) {
        uint32_t bits;
        memcpy(&bits, &svals[i], 4);
        __atomic_store_n(&sdst[i], bits, __ATOMIC_RELAXED);
    }
    static float last_d = -1.0f, last_e = -1.0f, last_g = -1.0f;
    if (last_g >= 0.0f && g != last_g) __atomic_add_fetch(&grass_gen, 1, __ATOMIC_RELEASE);
    if (log_change && (d != last_d || e != last_e || g != last_g))
        rt_log("patches: draw_dist (geometry %.2fx, enemies/NPCs %.2fx, enemy budget %u, grass %.2fx, dynamic grass %.2fx)",
               d, e, enemy_budget, g, dg);
    last_d = d, last_e = e, last_g = g;
}

static void apply_shadow_ctl(int init, int log_change) {
    int s_set = rt_patch_set("shadow_ctl");
    if (s_set < 0 || !page) return;
    static float boot_res = 1.0f;
    if (init) {
        int r = cfg_int("XC3_SHADOW_RES");
        if (r >= 4) boot_res = 4.0f;
        else if (r >= 2) boot_res = 2.0f;
        else boot_res = 1.0f;
        int m_set = rt_patch_set("shadow_mask");
        if (m_set >= 0 && boot_res > 1.0f && !cfg_get("XC3_SHADOW_FULL_MASK"))
            rt_patch_switch(m_set, 1);
    }
    float dist = (float)cfg_double("XC3_SHADOW_DISTANCE");
    if (!(dist >= 1.0f)) dist = 1.0f;
    if (dist > 4.0f) dist = 4.0f;
    float vals[3] = {boot_res, dist, 1.0f / dist};
    uint32_t *dst = (uint32_t *)((uint8_t *)page + 0x90);
    for (int i = 0; i < 3; i++) {
        uint32_t bits;
        memcpy(&bits, &vals[i], 4);
        __atomic_store_n(&dst[i], bits, __ATOMIC_RELAXED);
    }
    static float last_dist = -1.0f;
    if (log_change && (init || dist != last_dist))
        rt_log("patches: shadow_ctl (res %.0fx, full_mask %d, distance %.2fx)", boot_res,
               rt_patch_enabled(rt_patch_set("shadow_mask")), dist);
    last_dist = dist;
}
#endif

void rt_patches_init(void) {
#if RT_PATCH_COUNT
    if (!plat_mem_commit(RT_PATCH_PAGE, 0x1000))
        rt_fatal("patches: cannot commit the patch page at %#llx", RT_PATCH_PAGE);
    page = (void *)(uintptr_t)RT_PATCH_PAGE;
    for (int i = 0; i < RT_PATCH_COUNT; i++) {
        const char *e = cfg_get(sets[i].env);
        // a set with a row in the settings table takes its default from there; the generated default serves the rest
        rt_patch_on[i] = (uint8_t)(cfg_meta(sets[i].env) ? cfg_bool(sets[i].env) : e && *e ? strcmp(e, "0") != 0 : sets[i].on);
    }
    // Keep draw_dist enabled at boot so the expanded grass arenas are allocated once, letting draw/grass distance
    // sliders update live at 1.0x (multiplicative identity) without overflowing the grass cache.
    if (rt_patch_enabled(rt_patch_set("draw_dist"))) {
        rt_register_host(RT_PATCH_PAGE + GRASS_SYNC_HOOK, grass_sync_hook);
        rt_register_host(RT_PATCH_PAGE + MEM_OOM_HOOK, mem_oom_hook);
        rt_register_host(RT_PATCH_PAGE + POP_BUDGET_HOOK, pop_budget_hook);
        rt_register_host(RT_PATCH_PAGE + CONTACT_POOL_HOOK, contact_pool_hook);
        rt_register_host(RT_PATCH_PAGE + POP_REG_HOOK, pop_reg_hook);
    }
    apply_draw_dist(1);
    apply_shadow_ctl(1, 1);
    char list[512];
    size_t n = 0;
    list[0] = 0;
    for (int i = 0; i < RT_PATCH_COUNT; i++) {
        n += (size_t)snprintf(list + n, sizeof list - n, "%s%s %s", i ? ", " : "", sets[i].name,
                              rt_patch_on[i] ? "on" : "off");
        if (n >= sizeof list) n = sizeof list - 1;
    }
    rt_log("patches: %s (page %#llx)", list, RT_PATCH_PAGE);
#endif
}

void rt_patches_sync(void) {
#if RT_PATCH_COUNT
    if (!page) return;
    static unsigned seen;
    static int inited;
    unsigned v = cfg_version();
    if (inited && v == seen) return;
    inited = 1, seen = v;
    static const struct { const char *name, *key; } live[] = {
        {"shadows", "XC3_BETTER_SHADOWS"},
        {"no_mblur", "XC3_NO_MOTION_BLUR"}, {"no_dof", "XC3_NO_DOF"},
        {"improved_dof", "XC3_IMPROVED_DOF"}, {"lod", "XC3_MAX_LOD"},
    };
    for (size_t i = 0; i < sizeof live / sizeof *live; i++) {
        int s = rt_patch_set(live[i].name);
        if (s < 0) continue;
        int on = cfg_bool(live[i].key);
        if ((int)__atomic_load_n(&rt_patch_on[s], __ATOMIC_RELAXED) != on) {
            rt_patch_switch(s, on);
            rt_log("patches: %s %s (live)", live[i].name, on ? "on" : "off");
        }
    }
    apply_draw_dist(1);
    apply_shadow_ctl(0, 1);
    res_scene_sync();
#endif
}

int rt_patch_set(const char *name) {
#if RT_PATCH_COUNT
    for (int i = 0; i < RT_PATCH_COUNT; i++)
        if (!strcmp(sets[i].name, name)) return i;
#endif
    (void)name;
    return -1;
}

int rt_patch_enabled(int set) { return set >= 0 && set < RT_PATCH_COUNT && rt_patch_on[set]; }

void rt_patch_disable(int set) {
    if (set >= 0 && set < RT_PATCH_COUNT) rt_patch_on[set] = 0;
}

void rt_patch_switch(int set, int on) {
    if (set >= 0 && set < RT_PATCH_COUNT) __atomic_store_n(&rt_patch_on[set], (uint8_t)(on != 0), __ATOMIC_RELAXED);
}

void *rt_patch_page(void) {
#if RT_PATCH_COUNT
    return page;
#else
    return NULL;
#endif
}

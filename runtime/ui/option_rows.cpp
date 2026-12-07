// Settings pages (option_rows.h): option rows in a scrolling list, with the selected (controller) or hovered (mouse)
// row's description in a panel under the list.
//
// Adapted from SavageWindRecomp's runtime/ui/option_rows.mm (https://github.com/Revivedx/SavageWindRecomp @
// 575ad88e02f9a89a9a885d90039d48af33c982f4, MIT, Copyright (c) 2026 Revivedx and the Savage Wind Recomp contributors,
// Copyright (c) 2026 Peiikai): the row look, the left / right stepping and the hold speed-up. The list with the
// description under it, the status under each value and the option texts are this port's. The rows read and write
// cfg keys instead of a settings struct and take their text from the menu catalog (menu_text); the text field, radio
// and on-screen keyboard rows are not ported.
#include <initializer_list>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imgui.h"
#include "imgui_internal.h"   // SetKeyOwner, SetFocusID, NavCursorVisible

#include "ui/option_rows.h"

extern "C" {
#include "cfg.h"
#include "platform/platform.h"
#include "ui_text.h"
// host.h pulls in cpu.h, which is C only: the one function needed from it, as declared there.
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
}

static const ImU32 kAccent = IM_COL32(90, 220, 245, 255);
static const ImU32 kDim = IM_COL32(140, 158, 170, 255);
static const ImU32 kGrey = IM_COL32(100, 112, 122, 255);

static float g_scale = 1;
static bool g_focus_req, g_take_first;   // opt_focus_first: requested / this page's first row takes it
static char g_focus_key[64];             // opt_focus_key: the row that takes the cursor when it is next drawn
static bool g_held;                      // the last row's left / right has been held a while (steppers go faster)
static float g_slider_to;                // the place in its range a click on a slider's track asked for (0..1)
static float g_bottom;                   // opt_reserve_bottom: kept free under the list and its description
static bool g_disable_next;              // opt_disable_next: the next row is greyed out with g_disable_note
static UiTextId g_disable_note;
static bool g_status_next;               // opt_status_next: the next row shows g_status_note in place of its status
static UiTextId g_status_note;

// The description panel: this frame's hovered and selected rows, the page's first row, and the last one shown. text:
// what the setting does; sel: the text naming the option in effect, for a setting whose options differ in kind.
struct Desc { char text[512]; char sel[512]; };
static Desc g_hover, g_focus, g_first, g_shown;
static ImGuiID g_desc_page;

// disabled: the note of a row opt_disable_next greyed out. Whether the setting is live is not said here: the row
// says it under its value.
static void desc_set(Desc &d, UiTextId desc, UiTextId sel, const char *key, const char *disabled) {
    snprintf(d.text, sizeof d.text, "%s", menu_text(desc));
    snprintf(d.sel, sizeof d.sel, "%s", sel != UI_TEXT_COUNT ? menu_text(sel) : "");
    size_t n = strlen(d.text);
    if (disabled) snprintf(d.text + n, sizeof d.text - n, "\n\n%s", disabled);
    else if (key && cfg_from_env(key))
        snprintf(d.text + n, sizeof d.text - n, "\n\n%s %s", menu_text(UI_MENU_SET_BY_ENV), key);
}

// The status a row shows under its value: the note opt_status_next gave (a choice that cannot run until the game
// starts again), else the setting's own.
static UiTextId row_status(const CfgMeta *m) {
    if (g_status_next) return g_status_note;
    return m && !m->live ? UI_MENU_AFTER_RESTART : UI_MENU_ACTIVE;
}

void opt_focus_first(void) { g_focus_req = true; }

void opt_focus_key(const char *key) { snprintf(g_focus_key, sizeof g_focus_key, "%s", key); }

void opt_reserve_bottom(float h) { g_bottom = h; }

void opt_disable_next(UiTextId note) {
    g_disable_next = true;
    g_disable_note = note;
}

void opt_status_next(UiTextId note) {
    g_status_next = true;
    g_status_note = note;
}

// The description panel under the list is as high as the texts it shows: the general text and the option text, each
// wrapped in the panel's width, and never less than DESC_MIN_LINES lines. It takes the height of a longer text at once
// and gives room back a little each frame, so stepping between a short and a long description moves the rows above it
// smoothly instead of jumping. The texts measured are those of the frame before, which are the same once a page has
// settled: on a page's first frame the panel has its minimum height.
enum { DESC_MIN_LINES = 3 };
static float g_desc_h;   // the panel's height this frame, in pixels

// The height the panel needs for d in a width of inner_w pixels.
static float desc_wanted(const Desc &d, float inner_w) {
    const ImGuiStyle &st = ImGui::GetStyle();
    ImFont *font = ImGui::GetFont();
    float fs = ImGui::GetFontSize(), lh = fs + st.ItemSpacing.y, lines = 0;
    for (const char *t : {d.text, d.sel})
        if (t[0]) lines += ceilf(font->CalcTextSizeA(fs, FLT_MAX, inner_w, t).y / fs);
    float min = lh * (DESC_MIN_LINES + 1);   // the line spacing under the last line counts
    return fmaxf(min, lh * lines + 2 * st.WindowPadding.y);
}

void opt_begin(const char *id, float scale) {
    g_scale = scale;
    g_take_first = g_focus_req;
    g_focus_req = false;
    if (g_take_first) ImGui::NavMoveRequestCancel();   // this frame's move goes to the first row instead
    g_hover.text[0] = g_focus.text[0] = g_first.text[0] = 0;
    g_hover.sel[0] = g_focus.sel[0] = g_first.sel[0] = 0;
    ImGuiID page = ImGui::GetID(id);
    if (page != g_desc_page) g_shown = {};
    g_desc_page = page;
    // the list takes the page's width; under it the description panel takes the height its texts need
    float inner_w = ImGui::GetContentRegionAvail().x - 2 * ImGui::GetStyle().WindowPadding.x;
    float want = desc_wanted(g_shown, inner_w);
    g_desc_h = want > g_desc_h ? want : g_desc_h + (want - g_desc_h) * 0.25f;   // taller at once, shorter over frames
    ImVec2 avail = ImGui::GetContentRegionAvail();
    avail.y -= g_bottom + g_desc_h + 8 * scale;
    ImGui::PushID(id);
    ImGui::BeginChild("##rows", ImVec2(0, avail.y), ImGuiChildFlags_NavFlattened);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, 5 * scale));
}

void opt_end(void) {
    ImGui::PopStyleVar();
    ImGui::EndChild();
    // the hovered row (mouse) wins, else the selected one (controller), else the first row
    if (g_hover.text[0]) g_shown = g_hover;
    else if (g_focus.text[0]) g_shown = g_focus;
    else g_shown = g_first;
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.06f, 0.12f, 0.18f, 1));
    ImGui::BeginChild("##desc", ImVec2(0, g_desc_h), ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoScrollbar);
    ImGui::PopStyleColor();
    // what the setting does, and under it in the accent colour the option in effect
    if (g_shown.text[0]) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextUnformatted(g_shown.text);
        ImGui::PopTextWrapPos();
    }
    if (g_shown.sel[0]) {
        if (g_shown.text[0]) ImGui::Spacing();
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(ImVec4(0.35f, 0.86f, 0.96f, 1), "%s", g_shown.sel);
        ImGui::PopTextWrapPos();
    }
    ImGui::EndChild();
    ImGui::PopID();
}

// What a row shows besides its label.
struct RowView {
    const char *value;   // right side; "" for none
    bool is_default;     // the value is the setting's default: a dot before it, the value not highlighted
    bool dropdown;       // a choice list that opens on A / Enter / click
    const char *note;    // under the value instead of the status; NULL for none
    float slider;        // a range: the value's place in lo..hi as 0..1; negative when the row is not a slider
};

static void focus_row(bool to_key) {
    if (!g_take_first && !to_key) return;
    ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
    ImGui::SetNavCursorVisible(true);
    if (g_take_first) ImGui::SetScrollY(0);
    else ImGui::ScrollToItem(ImGuiScrollFlags_KeepVisibleEdgeY);
    g_take_first = false;
    if (to_key) g_focus_key[0] = 0;
}

// One row: draws it, handles A / click and left / right while selected. Returns 2 (A / click), -1 / +1 (left / right) or
// 0; always 0 for a row the environment fixes (greyed out, still selectable so its description shows).
static int row(const char *key, UiTextId label, UiTextId desc, UiTextId sel, const RowView &v) {
    const CfgMeta *m = cfg_meta(key);
    const char *disabled = g_disable_next ? menu_text(g_disable_note) : NULL;
    g_disable_next = false;
    UiTextId status = row_status(m);
    g_status_next = false;
    bool off = disabled || cfg_from_env(key) != 0;
    ImGui::PushID(key);
    ImVec2 p = ImGui::GetCursorScreenPos();
    // h whole pixels: ImGui truncates cursor positions, which rounds a fractional height the other way above the window's
    // top (negative y), so the page grew a pixel per row scrolled out and a row scrolled to the bottom was cut off
    float fs = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x, h = floorf(fs * 2.2f);
    ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));   // the row's own border shows the selection
    bool clicked = ImGui::InvisibleButton("##row", ImVec2(w, h), ImGuiButtonFlags_EnableNav);
    ImGui::PopStyleColor();
    focus_row(!strcmp(key, g_focus_key) || (!strncmp(key, "XC3_", 4) && !strcmp(key + 4, g_focus_key)));
    bool hov = ImGui::IsItemHovered(), foc = ImGui::IsItemFocused() && ImGui::GetCurrentContext()->NavCursorVisible;
    int step = clicked && !off ? 2 : 0;
    g_held = false;
    if (foc && !off && !v.dropdown) {
        // the left stick arrives as the D-pad (menu.cpp pad_events)
        if (ImGui::IsKeyPressed(ImGuiKey_GamepadDpadLeft) || ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) step = -1;
        if (ImGui::IsKeyPressed(ImGuiKey_GamepadDpadRight) || ImGui::IsKeyPressed(ImGuiKey_RightArrow)) step = 1;
        static const ImGuiKey steps[] = {ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_LeftArrow,
                                         ImGuiKey_RightArrow};
        for (ImGuiKey k : steps) {
            if (ImGui::GetKeyData(k)->DownDuration > 1.0f) g_held = true;
            // left and right belong to the row (navigation would otherwise move to the window beside it)
            ImGui::SetKeyOwner(k, ImGui::GetItemID());
        }
    }
    bool expanded = v.dropdown && ImGui::IsPopupOpen("##choices");
    if (foc || expanded) desc_set(g_focus, desc, sel, key, disabled);
    if (hov) desc_set(g_hover, desc, sel, key, disabled);
    if (!g_first.text[0]) desc_set(g_first, desc, sel, key, disabled);

    ImDrawList *dl = ImGui::GetWindowDrawList();
    ImFont *font = ImGui::GetFont();
    float r = 9 * g_scale, pad = 16 * g_scale, small = fs * 0.72f;
    bool active = hov || foc || expanded;
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), active ? IM_COL32(255, 255, 255, 22) : IM_COL32(0, 0, 0, 40), r);
    dl->AddRect(p, ImVec2(p.x + w, p.y + h),
                active ? (off ? IM_COL32(90, 220, 245, 120) : kAccent) : IM_COL32(255, 255, 255, off ? 18 : 38), r, 0,
                active ? 2.0f : 1.0f);
    float ty = p.y + fs * 0.25f, ny = p.y + fs * 1.3f;   // the label line and the note line under it
    float right = p.x + w - pad;                         // the value's right edge
    if (v.dropdown) {
        right -= fs * 1.15f;
        ImGui::RenderArrow(dl, ImVec2(right + fs * 0.4f, ty + fs * 0.15f),
                           off ? kGrey : kAccent, expanded ? ImGuiDir_Up : ImGuiDir_Down, 0.7f);
    }
    float value_left = right;
    if (v.slider >= 0 && v.value[0]) {   // a range: a track between the label and the value, with a grab handle
        float vw = ImGui::CalcTextSize(v.value).x;
        // the track ends a handle's radius short of the gap before the value, so the handle never reaches the text
        float tx1 = right - vw - fs * 1.4f - fs * 0.30f, tx0 = tx1 - fs * 6.0f;
        float cy = ty + fs * 0.52f, hh = fs * 0.30f;               // its centre line and the handle's radius
        ImU32 track = off ? IM_COL32(255, 255, 255, 18) : IM_COL32(255, 255, 255, active ? 60 : 40);
        dl->AddRectFilled(ImVec2(tx0, cy - hh * 0.28f), ImVec2(tx1, cy + hh * 0.28f), track, hh * 0.28f);
        float hx = tx0 + (tx1 - tx0) * (v.slider < 0 ? 0 : v.slider > 1 ? 1 : v.slider);
        if (hx > tx0)   // the part of the track up to the handle, in the accent colour
            dl->AddRectFilled(ImVec2(tx0, cy - hh * 0.28f), ImVec2(hx, cy + hh * 0.28f),
                              off ? kGrey : active ? kAccent : IM_COL32(120, 205, 225, 255), hh * 0.28f);
        dl->AddCircleFilled(ImVec2(hx, cy), hh, off ? kGrey : active ? kAccent : IM_COL32(200, 225, 235, 255));
        // The pointer sets the value: a click or a drag anywhere on the row puts the handle at the pointer's place in
        // the track, held at an end when it is past it. A click that misses the track is not left to become an A press,
        // which would step the value and take the top round to the bottom.
        if (!off && (clicked || (ImGui::IsItemActive() && ImGui::IsMouseDown(0)))) {
            float mx = ImGui::GetIO().MousePos.x;
            g_slider_to = mx <= tx0 ? 0 : mx >= tx1 ? 1 : (mx - tx0) / (tx1 - tx0);
            step = 3;   // not a step: a place to go
        }
        value_left = tx0;   // the label stops where the track begins; the value stays at the row's right edge
    }
    if (v.value[0]) {
        ImVec2 size = ImGui::CalcTextSize(v.value);
        float vx = right - size.x;
        ImU32 color = off ? kGrey : v.is_default ? IM_COL32(195, 212, 222, 255) : IM_COL32_WHITE;
        if (v.dropdown && vx < p.x + w * 0.45f) {
            vx = p.x + w * 0.45f;
            ImGui::PushStyleColor(ImGuiCol_Text, color);
            ImGui::RenderTextEllipsis(dl, ImVec2(vx, ty), ImVec2(right, ty + fs), right, right, v.value, nullptr, &size);
            ImGui::PopStyleColor();
        } else {
            dl->AddText(ImVec2(vx, ty), color, v.value);
        }
        if (v.slider < 0) value_left = vx;
    }
    // under the value: the note the page gave, else "active" / "after restart", right-aligned with the value
    if (v.note || (!off && m)) {
        const char *t = v.note ? v.note : menu_text(status);
        float tw = font->CalcTextSizeA(small, FLT_MAX, 0, t).x;
        ImU32 c = v.note                    ? IM_COL32(220, 170, 100, 255)
                  : status == UI_MENU_ACTIVE ? IM_COL32(120, 200, 150, 255)
                                             : IM_COL32(200, 150, 90, 255);
        dl->AddText(font, small, ImVec2(right - tw, ny), c, t);
    }
    // the label and its note, clipped before the value
    ImVec4 clip(p.x, p.y, value_left - fs, p.y + h);   // a long label stops an em short of the value
    dl->AddText(font, fs, ImVec2(p.x + pad, ty), off ? kGrey : IM_COL32(230, 242, 250, 255), menu_text(label), NULL, 0,
                &clip);
    // a greyed row says why under its label; a live one says when it applies under its value
    const char *note = disabled ? disabled : off ? menu_text(UI_MENU_SET_BY_ENV) : NULL;
    if (note) dl->AddText(font, small, ImVec2(p.x + pad, ny), off ? IM_COL32(200, 150, 90, 255) : kDim, note);
    else if (v.is_default)   // the value is the setting's default: a dot before it
        dl->AddCircleFilled(ImVec2(value_left - fs * 0.42f, ty + fs * 0.5f), fs * 0.09f, kDim);
    ImGui::PopID();
    return off ? 0 : step;
}

// ---- writing a setting: at once in memory (live settings follow), to xc3.ini a moment later (opt_save_tick)
static uint64_t g_save_at;   // plat_now_ns deadline of the pending write; 0 none
static bool g_save_logged;

static void apply(const char *key, const char *value) {
    if (*value) {
        cfg_set(key, value);
    } else {   // the automatic choice: the key unset, its line removed from xc3.ini
        const char *k = key;
        cfg_reset(&k, 1);
    }
    opt_save_soon();
}

void opt_save_soon(void) { g_save_at = plat_now_ns() + 400000000ull; }

int opt_save_tick(int force) {
    if (!g_save_at || (!force && plat_now_ns() < g_save_at)) return g_save_at != 0;
    g_save_at = 0;
    if (!cfg_save() && !g_save_logged) {
        g_save_logged = true;
        rt_log("menu: could not write xc3.ini; the changed settings hold for this session");
    }
    return 0;
}

// ---- rows

bool opt_toggle(const char *key, UiTextId label, UiTextId desc, bool inverted) {
    const CfgMeta *m = cfg_meta(key);
    bool set = cfg_bool(key) != 0, def = m && strcmp(m->def, "0") != 0;
    bool on = set != inverted;   // what the row shows
    RowView v = {menu_text(on ? UI_MENU_ON : UI_MENU_OFF), set == def, false, NULL, -1.0f};
    if (!row(key, label, desc, UI_TEXT_COUNT, v)) return false;
    apply(key, set ? "0" : "1");
    return true;
}

bool opt_button(const char *id, UiTextId label, UiTextId desc, const char *value) {
    RowView v = {value ? value : "", false, false, NULL, -1.0f};
    return row(id, label, desc, UI_TEXT_COUNT, v) == 2;
}

void opt_group(UiTextId title) {
    ImGui::Dummy(ImVec2(0, 6 * g_scale));
    ImGui::TextColored(ImVec4(0.35f, 0.86f, 0.96f, 1), "%s", menu_text(title));
}

void opt_text(const char *text, bool warn) {
    ImGui::PushTextWrapPos(0);
    if (warn) ImGui::TextColored(ImVec4(0.95f, 0.66f, 0.40f, 1), "%s", text);
    else ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
}

void opt_text(UiTextId text, bool warn) { opt_text(menu_text(text), warn); }

bool opt_begin_section(UiTextId title, bool expand) {
    char name[128];
    snprintf(name, sizeof name, "%s###section%d", menu_text(title), title);
    if (expand) ImGui::SetNextItemOpen(true);
    bool open = ImGui::CollapsingHeader(name);
    focus_row(false);
    if (ImGui::IsItemFocused() && GImGui->NavCursorVisible)
        desc_set(g_focus, UI_MENU_SECTION_DESC, UI_TEXT_COUNT, nullptr, nullptr);
    if (ImGui::IsItemHovered()) desc_set(g_hover, UI_MENU_SECTION_DESC, UI_TEXT_COUNT, nullptr, nullptr);
    if (!g_first.text[0]) desc_set(g_first, UI_MENU_SECTION_DESC, UI_TEXT_COUNT, nullptr, nullptr);
    if (open) ImGui::Indent(10 * g_scale);
    return open;
}

void opt_end_section() { ImGui::Unindent(10 * g_scale); }

bool opt_choice_list(const char *key, UiTextId label, const char *const *values, const char *const *names, int n,
                      UiTextId desc, int cur, const char *note, const UiTextId *sel) {
    const CfgMeta *m = cfg_meta(key);
    const char *now = cfg_value(key);
    if (cur < 0)
        for (int i = 0; i < n; i++)
            if (!strcmp(values[i], now)) cur = i;
    int def = -1;
    for (int i = 0; m && i < n; i++)
        if (!strcmp(values[i], m->def)) def = i;
    RowView v = {cur >= 0 ? names[cur] : now, cur >= 0 && cur == def, n >= 4, note, -1.0f};
    int step = row(key, label, desc, sel && cur >= 0 ? sel[cur] : UI_TEXT_COUNT, v);
    int nv;
    if (v.dropdown) {
        ImRect anchor(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
        ImGui::PushID(key);
        if (step == 2) ImGui::OpenPopup("##choices");
        nv = cur;
        ImGuiID popup = ImGui::GetID("##choices");
        if (ImGui::IsPopupOpen("##choices") && ImGui::BeginComboPopup(popup, anchor, ImGuiComboFlags_HeightRegular)) {
            for (int i = 0; i < n; i++) {
                ImGui::PushID(i);
                if (ImGui::Selectable(names[i], i == cur)) nv = i;
                if (i == (cur < 0 ? 0 : cur)) ImGui::SetItemDefaultFocus();
                if (sel && (ImGui::IsItemHovered() ||
                            (ImGui::IsItemFocused() && GImGui->NavCursorVisible)))
                    desc_set(g_hover, desc, sel[i], key, nullptr);
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        ImGui::PopID();
    } else if (!step || n <= 0) return false;
    else if (cur < 0) nv = 0;
    else if (step == 2) nv = (cur + 1) % n;               // A / click: the next value, round to the first
    else nv = cur + step < 0 ? 0 : cur + step >= n ? n - 1 : cur + step;   // left / right stop at the ends
    if (nv == cur) return false;
    apply(key, values[nv]);
    return true;
}

bool opt_choice(const char *key, UiTextId label, const UiTextId *names, int n, UiTextId desc, const char *note,
                 const UiTextId *sel) {
    enum { MAX = 32 };
    const CfgMeta *m = cfg_meta(key);
    const char *values[MAX], *shown[MAX];
    char buf[256];
    int k = 0;
    if (m && !m->def[0]) values[k++] = "";   // the automatic choice
    snprintf(buf, sizeof buf, "%s", m && m->values ? m->values : "");
    for (char *s = buf, *e; *s && k < MAX; s = e) {
        e = strchr(s, '|');
        if (e) *e++ = 0;
        else e = s + strlen(s);
        values[k++] = s;
    }
    if (n > k) n = k;
    for (int i = 0; i < n; i++) shown[i] = menu_text(names[i]);
    return opt_choice_list(key, label, values, shown, n, desc, -1, note, sel);
}

bool opt_slider(const char *key, UiTextId label, float lo, float hi, UiTextId desc, float step, const char *fmt) {
    const CfgMeta *m = cfg_meta(key);
    double v = cfg_double(key), def = m ? strtod(m->def, NULL) : lo;
    char shown[48];
    snprintf(shown, sizeof shown, fmt, v);
    float place = hi > lo ? (float)((v - lo) / (hi - lo)) : 0;   // the value's place in the range
    RowView rv = {shown, fabs(v - def) < step * 0.01, false, NULL, place};
    int s = row(key, label, desc, UI_TEXT_COUNT, rv);
    if (!s) return false;
    if (s == 3) {   // a click on the track: the nearest step to the place asked for
        double at = lo + (double)g_slider_to * (hi - lo);
        double near = round((at - lo) / step) * step + lo;
        near = near < lo ? lo : near > hi ? hi : near;
        if (fabs(near - v) < step * 0.01) return false;
        char at_out[32];
        snprintf(at_out, sizeof at_out, "%g", step >= 1 ? (double)lround(near) : near);
        apply(key, at_out);
        return true;
    }
    int steps = g_held && (hi - lo) > 40 * step ? 10 : 1;   // held: ten steps at a time over a long range
    double n = round(v / step) * step + (s == 2 ? step : s * step * steps);
    // A and left / right all stop at the ends: the track shows where the value is, so taking the top round to the
    // bottom would look like a jump
    n = n < lo ? lo : n > hi ? hi : n;
    if (fabs(n) < step * 0.01) n = 0.0;
    if (fabs(n - v) < step * 0.01) return false;
    char out[32];
    if (step >= 1) snprintf(out, sizeof out, "%d", (int)lround(n));
    else {
        double r = round(n / step) * step;
        if (fabs(r) < step * 0.01) r = 0.0;
        snprintf(out, sizeof out, "%g", r);
    }
    apply(key, out);
    return true;
}

// ---- binding rows (the remapping rows of the Controls tab): a label and three cells, each its own nav item

// Text centred (left-aligned when centred is false) in [x0, x1] on a row from y to y + h, at the font size or smaller so
// a long name ("Нажатие правого стика", "Стрелка вправо") fits; under 65 % it is clipped instead.
static void fit_text(ImDrawList *dl, float x0, float x1, float y, float h, ImU32 col, const char *t, bool centred) {
    ImFont *font = ImGui::GetFont();
    float fs = ImGui::GetFontSize(), room = x1 - x0, tw = font->CalcTextSizeA(fs, FLT_MAX, 0, t).x;
    if (tw > room) {
        fs = fmaxf(fs * room / tw, fs * 0.65f);
        tw = font->CalcTextSizeA(fs, FLT_MAX, 0, t).x;
    }
    float x = centred && tw < room ? x0 + (room - tw) * 0.5f : x0;
    ImVec4 clip(x0, y, x1, y + h);
    dl->AddText(font, fs, ImVec2(x, y + (h - fs) * 0.5f), col, t, NULL, 0, &clip);
}

// ---- binding rows (the remapping rows of the Controls tab)
//
// Each action is one row the height of the other rows: its label on the left, and on the right three cells side by
// side, each as wide as its own text: the first key, the second key, and the controller button. The cells are what the
// other settings rows show as one value, so the page reads like the rest of the menu. Each enabled cell is its own
// navigation item (left and right move between them); a disabled one is drawn greyed and takes no cursor.

// The width of a cell: its text and the padding on both sides, never less than an empty cell's dash.
static float bind_cell_w(const char *t, float fs) {
    float tw = ImGui::GetFont()->CalcTextSizeA(fs, FLT_MAX, 0, t && t[0] ? t : "-").x;
    return tw + 20 * g_scale;
}

// The left edge of cell c in a row of width w whose cells end at the row's right edge.
static float bind_cell_x(const char *const cells[3], float w, int c, float fs) {
    float x = w;
    for (int i = 2; i >= c; i--) x -= bind_cell_w(cells[i], fs) + (i > c ? 8 * g_scale : 0);
    return x;
}

int opt_bind_row(const char *key, const char *label, UiTextId desc, const char *const cells[3], const bool enabled[3],
                 const char *note) {
    ImGui::PushID(key);
    ImVec2 p = ImGui::GetCursorScreenPos();
    float fs = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x, h = floorf(fs * 2.2f);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    float r = 8 * g_scale, pad = 6 * g_scale, small = fs * 0.86f;
    // the chips on the right: [key 1] [key 2] [controller]
    float cx[3], cw[3];
    for (int c = 0; c < 3; c++) {
        cw[c] = bind_cell_w(cells[c], small);
        cx[c] = bind_cell_x(cells, w, c, fs);
    }
    float chips_left = cx[0] + p.x - fs * 0.6f;
    // the label, clipped before the chips
    ImVec4 clip(p.x, p.y, chips_left, p.y + h);
    dl->AddText(ImGui::GetFont(), fs, ImVec2(p.x + 16 * g_scale, p.y + fs * 0.25f), IM_COL32(230, 242, 250, 255), label,
                NULL, 0, &clip);
    int result = -1;
    bool row_foc = false, row_hov = false;
    for (int c = 0; c < 3; c++) {
        ImVec2 a(cx[c] + p.x, p.y + (h - fs * 1.35f) * 0.5f), b(a.x + cw[c], a.y + fs * 1.35f);
        const char *t = cells[c] && cells[c][0] ? cells[c] : "-";
        if (!enabled[c]) {   // not a nav item: the cursor skips it
            dl->AddRect(a, b, IM_COL32(255, 255, 255, 14), r);
            fit_text(dl, a.x + pad, b.x - pad, a.y, b.y - a.y, kGrey, t, true);
            continue;
        }
        ImGui::SetCursorScreenPos(a);
        ImGui::PushID(c);
        ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));   // the cell's own border shows the selection
        bool clicked = ImGui::InvisibleButton("##cell", ImVec2(cw[c], b.y - a.y), ImGuiButtonFlags_EnableNav);
        ImGui::PopStyleColor();
        char id[80];
        snprintf(id, sizeof id, "%s#%d", key, c);
        bool to_key = g_focus_key[0] && !strcmp(id, g_focus_key);
        if (g_take_first || to_key) {
            ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
            ImGui::SetNavCursorVisible(true);
            if (g_take_first) ImGui::SetScrollY(0);
            else ImGui::ScrollToItem(ImGuiScrollFlags_KeepVisibleEdgeY);
            g_take_first = false;
            if (to_key) g_focus_key[0] = 0;
        }
        bool hov = ImGui::IsItemHovered(), foc = ImGui::IsItemFocused() && ImGui::GetCurrentContext()->NavCursorVisible;
        row_foc |= foc;
        row_hov |= hov;
        if (clicked) result = c;
        if (foc && (ImGui::IsKeyPressed(ImGuiKey_Delete, false) || ImGui::IsKeyPressed(ImGuiKey_Backspace, false) ||
                    ImGui::IsKeyPressed(ImGuiKey_GamepadFaceUp, false)))
            result = 10 + c;
        dl->AddRectFilled(a, b, hov || foc ? IM_COL32(255, 255, 255, 30) : IM_COL32(0, 0, 0, 50), r);
        dl->AddRect(a, b, hov || foc ? kAccent : IM_COL32(255, 255, 255, 46), r, 0, hov || foc ? 2.0f : 1.0f);
        fit_text(dl, a.x + pad, b.x - pad, a.y, b.y - a.y, IM_COL32(255, 255, 255, 255), t, true);
        ImGui::PopID();
    }
    char k[64];
    snprintf(k, sizeof k, "XC3_%s", key);
    if (row_foc) desc_set(g_focus, desc, UI_TEXT_COUNT, k, NULL);
    if (row_hov) desc_set(g_hover, desc, UI_TEXT_COUNT, k, NULL);
    if (!g_first.text[0]) desc_set(g_first, desc, UI_TEXT_COUNT, k, NULL);
    if (note && (row_foc || row_hov)) {   // e.g. what moved here, after the description
        Desc &d = row_hov ? g_hover : g_focus;
        size_t n = strlen(d.text);
        snprintf(d.text + n, sizeof d.text - n, "\n\n%s", note);
    }
    ImGui::SetCursorScreenPos(p);
    ImGui::Dummy(ImVec2(w, h));
    ImGui::PopID();
    return result;
}

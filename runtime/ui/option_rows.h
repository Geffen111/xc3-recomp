// Settings pages (ui/option_rows.cpp): option rows in a scrolling list, and the selected (controller) or hovered (mouse)
// row's description in a panel under the list. Each row shows a setting of the cfg table (cfg.h) and changes it
// a click steps it (toggle, next value) or opens its dropdown. A row marks the default value, says "after restart" when
// the setting is read at start, and is greyed out with a note when an environment variable fixes it.
//
//   opt_begin("##screen", scale);
//   opt_toggle("XC3_FULLSCREEN", UI_MENU_FULLSCREEN, UI_MENU_FULLSCREEN_DESC);
//   opt_end();
//
// key: the setting's XC3_ name, which must have a cfg_meta row. Present path only (ImGui).
#pragma once
#include "imgui.h"

extern "C" {
#include "ui_text.h"
}

void opt_begin(const char *id, float scale);
void opt_end(void);
// The height the next page leaves free under its list and description (the menu's bottom row).
void opt_reserve_bottom(float h);
// The next page's first row takes the controller's cursor (opening the menu, switching tabs).
void opt_focus_first(void);
// The row of key (or button id) takes the cursor, scrolled into view, when it is next drawn.
void opt_focus_key(const char *key);
// The next row is greyed out like one the environment fixes, with note under its label and in its description.
void opt_disable_next(UiTextId note);
// The next row shows note under its value in place of "Active" / "After restart": a choice that cannot run until
// the game starts again (DLSS without the Streamline DLLs).
void opt_status_next(UiTextId note);

// Page text that is not a row: a group heading in the accent colour, a wrapped paragraph (warn: the warning colour).
void opt_group(UiTextId title);
void opt_text(UiTextId text, bool warn = false);
void opt_text(const char *text, bool warn = false);
// An expandable group. Draw its rows and call opt_end_section() if it is open. expand opens it for a test capture.
bool opt_begin_section(UiTextId title, bool expand);
void opt_end_section();

// The return value of every row: true when it changed the setting this frame.
// inverted: the row shows "on" while the key is 0 (a setting whose key names the opposite).
bool opt_toggle(const char *key, UiTextId label, UiTextId desc, bool inverted = false);
// One name per value of the key's cfg_meta values list, in its order. When the key has no fixed default (an empty
// def), names[0] is the automatic choice (the key unset) and names[1..] follow the values. note: a short line under
// the value in place of the status. sel: one text per name, shown under the description while that option is in
// effect (NULL: none). Lists with four or more entries open a dropdown.
bool opt_choice(const char *key, UiTextId label, const UiTextId *names, int n, UiTextId desc,
                const char *note = nullptr, const UiTextId *sel = nullptr);
// A choice over a list the caller builds (devices, window sizes): values[i] is written, names[i] shown; "" means the key
// unset. cur: the index in effect, -1 to find cfg_value(key) in values (no match: the value shown as it is). sel: one
// text per value, as opt_choice's.
bool opt_choice_list(const char *key, UiTextId label, const char *const *values, const char *const *names, int n,
                      UiTextId desc, int cur = -1, const char *note = nullptr, const UiTextId *sel = nullptr);
// A row that runs an action: true on A or a click. id: unique on the page and not a setting ("##copy_info"); value:
// shown on the right ("" none).
bool opt_button(const char *id, UiTextId label, UiTextId desc, const char *value = "");
// lo..hi in steps of step (left and right held for a second go ten times as fast); fmt formats the value ("%.0f %%").
bool opt_slider(const char *key, UiTextId label, float lo, float hi, UiTextId desc, float step = 1,
                const char *fmt = "%g");

// Binding rows (remapping on the Controls tab): each action is one row, its label and then three cells on the right,
// each as wide as its text and selectable on its own (left / right move between them): the first key, the second key
// and the controller button.
// opt_bind_row: key is the setting's name without XC3_ (BIND_A; the description names it when the environment sets
// it); a disabled cell shows its text greyed and takes no cursor; note (NULL none) follows the description. Returns
// the cell A / Enter / a click activated (0..2), 10 + the cell Delete, Backspace or X cleared, or -1.
int opt_bind_row(const char *key, const char *label, UiTextId desc, const char *const cells[3], const bool enabled[3],
                 const char *note = nullptr);

// xc3.ini is written a moment after the last change (a held slider would rewrite it every frame) and when the menu
// closes. opt_save_tick: on every frame the menu lays out; force: write now if anything is pending. 1 while a write is
// pending.
int opt_save_tick(int force);
// A change made outside a row (Reset, F10): xc3.ini is written as after a row's change.
void opt_save_soon(void);

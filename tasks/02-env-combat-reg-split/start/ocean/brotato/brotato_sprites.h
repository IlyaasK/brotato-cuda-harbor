/* Shared sprite layer: the game's own art for the viewer.
 *
 * Moved verbatim out of brotato.cu so the CPU/browser renderer (brotato.h's
 * puf_render) draws exactly what the CUDA desktop viewer draws.  Loads from
 * BROTATO_ASSETS (a recovered asset root with game/ and abyss/ subtrees),
 * defaulting to resources/brotato, which is what the browser build preloads.
 * With no art present every caller keeps its primitive-shape fallback.
 */
#ifndef BT_SPRITES_H
#define BT_SPRITES_H
#include "raylib.h"
#include "brotato_core.h"

// Optional real-game sprites. Point BROTATO_ASSETS at a local directory holding
// `kind_paths.txt` / `weapon_paths.txt` (one PNG path per BT kind / weapon id,
// empty line = none) and a `game/` copy of the recovered project for the fixed
// sprites. No game art ships with the repo: without BROTATO_ASSETS the viewer
// draws the primitive shapes below.
//
// Character appearance is indexed by the RUN's BtState.character (0 bull,
// 1 knight, 2 demon): the shared potato body/legs plus the character's own
// appearance layers from items/characters/<name>/, stacked in the source's
// appearance-depth order (player.gd apply_items_effects): tail (depth -1100)
// and the back accessory (-100) behind the body, then mouth (250), eyes
// (500..1200) and the front accessory (demon front ear 500 / knight helmet
// 1000) in front. A character with no layer for a stage leaves it empty and the
// draw is skipped, so one character's body is never dressed in another's art.
//
// LIMITATIONS of the static art (no animation data is in the numeric core):
//   * one frame per enemy/weapon/projectile PNG; the source's per-entity
//     AnimationPlayer clips (walk/idle/death) are not played.
//   * enemy sprites are anchored at the body root (ex,ey): per-kind Sprite
//     node offsets (e.g. butcher.tscn's Sprite at (0,-64)) are not in the
//     numeric tables, so tall bosses sit lower than the game.
typedef struct {
    int on;
    Texture2D kind[BT_NKINDS];
    Texture2D neutral[BT_NNEUTRALS];
    Texture2D weapon[BT_NWEAPONS];
    Texture2D potato, legs;
    Texture2D chr_tail[BT_NCHARACTERS], chr_back[BT_NCHARACTERS];
    Texture2D chr_mouth[BT_NCHARACTERS], chr_eyes[BT_NCHARACTERS];
    Texture2D chr_front[BT_NCHARACTERS];
    Texture2D material, fruit, box, bullet, bullet_enemy;
} BtSprites;
static BtSprites g_spr;

// The character whose stats THIS batch runs (BtState.character is the resolved
// BT_CHARACTERS index), bounds-guarded so a hand-built state cannot index out.
static unsigned short bt_render_char(const BtState* s) {
    return (s->character < (unsigned short)BT_NCHARACTERS)
        ? s->character : (unsigned short)BT_CHARACTER_BULL;
}

#if !defined(__CUDA_ARCH__)
// Character config token ("bull" / "knight" / "demon") read from the generated
// table the [env] `character` key is resolved against, so the window title and
// the HUD always name the character this batch actually runs instead of a fixed
// one. Host-only for the same reason as the resolvers above: BT_HOST_ONLY erases
// BT_CHARACTERS[].name (a char* field) in the device pass.
static const char* bt_character_token(unsigned short id) {
    return (id < (unsigned short)BT_NCHARACTERS) ? BT_CHARACTERS[id].name : "?";
}
#endif

static Texture2D bt_spr_load(const char* path) {
    Texture2D t = {0};
    if (path && path[0] && FileExists(path)) {
        t = LoadTexture(path);
        SetTextureFilter(t, TEXTURE_FILTER_BILINEAR);
    }
    return t;
}

static void bt_spr_load_list(const char* dir, const char* file, Texture2D* out, int n) {
    FILE* f = fopen(TextFormat("%s/%s", dir, file), "r");
    if (!f) return;
    char line[1024];
    for (int i = 0; i < n && fgets(line, sizeof(line), f); i++) {
        line[strcspn(line, "\r\n")] = 0;
        out[i] = bt_spr_load(line);
    }
    fclose(f);
}

static void bt_spr_init(void) {
    /* BROTATO_ASSETS points at a recovered asset root (game/ + abyss/).  When it
     * is unset, fall back to resources/brotato, which is where the browser build
     * preloads the same tree (and where the desktop build can stage it).  With
     * neither present the viewer draws its primitive-shape fallbacks. */
    const char* dir = getenv("BROTATO_ASSETS");
    if (dir == NULL || dir[0] == '\0') dir = "resources/brotato";
    if (!dir || !dir[0]) return;
    bt_spr_load_list(dir, "kind_paths.txt", g_spr.kind, BT_NKINDS);
    bt_spr_load_list(dir, "weapon_paths.txt", g_spr.weapon, BT_NWEAPONS);
    /* Neutral ids are a separate domain: zone-0 tree id 1 is NOT enemy
     * id 1 (Anglerfish). Both domains share the core entity-slot array. */
    g_spr.neutral[0] = bt_spr_load(TextFormat("%s/abyss/dlcs/dlc_1/neutrals/tree/tree.png", dir));
    g_spr.neutral[1] = bt_spr_load(TextFormat("%s/game/entities/units/neutral/tree.png", dir));
/* tokens MUST match BT_CHARACTERS[].name in brotato_characters.h (bull/knight/
 * demon); they are only the items/characters/<dir> names on disk. */
#define BT_SPR(field, rel) g_spr.field = bt_spr_load(TextFormat("%s/game/%s", dir, rel))
    BT_SPR(potato, "entities/units/player/potato.png");
    BT_SPR(legs, "entities/units/player/legs.png");
    {
        static const char* const cname[BT_NCHARACTERS] = { "bull", "knight", "demon" };
        for (int c = 0; c < BT_NCHARACTERS; c++) {
            char p[512];
            snprintf(p, sizeof(p), "%s/game/items/characters/%s/%s_eyes.png",
                     dir, cname[c], cname[c]);
            g_spr.chr_eyes[c] = bt_spr_load(p);
            snprintf(p, sizeof(p), "%s/game/items/characters/%s/%s_mouth.png",
                     dir, cname[c], cname[c]);
            g_spr.chr_mouth[c] = bt_spr_load(p);
        }
    }
    BT_SPR(chr_tail[BT_CHARACTER_DEMON], "items/characters/demon/demon_tail.png");
    BT_SPR(chr_back[BT_CHARACTER_DEMON], "items/characters/demon/demon_ear_back.png");
    BT_SPR(chr_front[BT_CHARACTER_DEMON], "items/characters/demon/demon_ear_front.png");
    BT_SPR(chr_front[BT_CHARACTER_KNIGHT], "items/characters/knight/knight_helmet.png");
    BT_SPR(material, "items/materials/material_0000.png");
    BT_SPR(fruit, "items/consumables/fruit/fruit.png");
    BT_SPR(box, "items/consumables/item_box/item_box.png");
    BT_SPR(bullet, "projectiles/bullet_ghost_scepter/bullet_scepter_0000.png");
    BT_SPR(bullet_enemy, "projectiles/bullet_enemy/bullet_enemy.png");
#undef BT_SPR
    g_spr.on = g_spr.potato.id != 0;
}

// Draw a texture centred at screen (x, y), scaled by sc, rotated (degrees),
// optionally mirrored horizontally.
static void bt_spr_draw(Texture2D t, float x, float y, float sc, float deg, int flip, Color tint) {
    if (t.id == 0) return;
    float w = (float)t.width, h = (float)t.height;
    Rectangle src = {0, 0, flip ? -w : w, h};
    Rectangle dst = {x, y, w * sc, h * sc};
    DrawTexturePro(t, src, dst, (Vector2){w * sc * 0.5f, h * sc * 0.5f}, deg, tint);
}

#endif  /* BT_SPRITES_H */

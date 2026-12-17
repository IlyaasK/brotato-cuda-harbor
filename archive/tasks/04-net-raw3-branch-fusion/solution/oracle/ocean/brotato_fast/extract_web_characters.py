#!/usr/bin/env python3
"""Extract ALL 63 retail Brotato characters (49 base + 14 Abyssal Terrors DLC)
directly from the recovered Godot 3.x .tres files into web_characters_gen.h
and stage their 96x96 portrait PNGs into build/brotato_web_assets/chars/.

Zero edits to brotato_fast_core.h or brotato_characters.h (training stays untouched).
"""

import os
import re
import shutil
import sys

REPO = "/home/ilyaas/workspace/github.com/IlyaasK/brotato-rl"
BASE_ROOT = os.path.join(REPO, "brotato_recovered")
DLC_ROOT = os.path.join(REPO, "brotato_abyss")
PUF = os.path.join(REPO, "Pufferlib")
WPN_H = os.path.join(PUF, "ocean/brotato/brotato_weapons.h")
ITEM_H = os.path.join(PUF, "ocean/brotato/brotato_items.h")
OUT_H = os.path.join(PUF, "ocean/brotato_fast/web_characters_gen.h")
ASSET_DIR = os.path.join(PUF, "build/brotato_web_assets/chars")

STAT_MAP = {
    "stat_max_hp": 0,
    "stat_hp_regeneration": 1,
    "stat_armor": 2,
    "stat_speed": 3,
    "stat_dodge": 4,
    "stat_percent_damage": 5,
    "stat_melee_damage": 6,
    "stat_ranged_damage": 7,
    "stat_elemental_damage": 8,
    "stat_crit_chance": 9,
    "stat_luck": 10,
    "stat_crit_damage": 11,
    "stat_harvesting": 12,
    "stat_curse": 13,
    "stat_accuracy": 14,
    "stat_attack_speed": 15,
    "stat_engineering": 16,
    "stat_lifesteal": 17,
    "stat_range": 18,
}

STAT_NAMES = [
    "Max HP", "HP Regen", "Armor", "% Speed", "% Dodge",
    "% Damage", "Melee Dmg", "Ranged Dmg", "Elemental Dmg", "% Crit",
    "Luck", "Crit Dmg", "Harvesting", "Curse", "Accuracy",
    "% Atk Speed", "Engineering", "% Lifesteal", "Range"
]

SET_MAP = {
    "set_blade": 0, "set_medical": 1, "set_unarmed": 2, "set_support": 3,
    "set_fire": 4, "set_blunt": 5, "set_heavy": 6, "set_precise": 7,
    "set_primitive": 8, "set_gun": 9, "set_explosive": 10, "set_ethereal": 11,
    "set_tool": 12, "set_medieval": 13, "set_legendary": 14, "set_naval": 15,
    "set_musical": 16,
}

# Dynamic link source kinds
LINK_NONE = 0
LINK_STAT = 1          # denom = step, extra = stat_idx (0..18)
LINK_MATERIALS = 2
LINK_MISSING_HP = 3    # percent missing HP (0..100)
LINK_LIVING_TREES = 4
LINK_STRUCTURES = 5
LINK_UNIQUE_WPNS = 6
LINK_EXTRA_WPNS = 7    # total equipped weapons
LINK_FREE_SLOTS = 8
LINK_T4_WPNS = 9
LINK_T1_WPNS = 10
LINK_T4_ITEMS = 11
LINK_T1_ITEMS = 12
LINK_DIFF_ITEMS = 13
LINK_DUP_ITEMS = 14
LINK_BAITS = 15
LINK_PETS = 16

# Special target IDs for links (0..18 = BT_NSTATS, >=19 = special)
TGT_EXPL_SIZE = 19
TGT_STRUCT_ATKSPD = 20
TGT_XP_GAIN = 21

# Class bonus stat IDs
CB_NONE = 0
CB_ATK_SPD = 1
CB_RANGE = 2
CB_PCT_DMG = 3
CB_FLAT_DMG = 4
CB_LIFESTEAL = 5
CB_CRIT_DMG = 6


def resolve_res(res_path):
    rel = res_path.replace("res://", "")
    for r in (BASE_ROOT, DLC_ROOT):
        p = os.path.join(r, rel)
        if os.path.exists(p):
            return p
    return None


def parse_ext_resources(txt):
    ext = {}
    for m in re.finditer(r'\[ext_resource\s+path="([^"]+)"\s+type="([^"]+)"\s+id=(\d+)\]', txt):
        ext[int(m.group(3))] = (m.group(1), m.group(2))
    return ext


def parse_resource_fields(txt):
    fields = {}
    in_res = False
    for line in txt.splitlines():
        s = line.strip()
        if s == "[resource]":
            in_res = True
            continue
        if in_res and s.startswith("["):
            break
        if in_res and "=" in s:
            k, v = s.split("=", 1)
            fields[k.strip()] = v.strip()
    return fields


def load_weapon_table():
    txt = open(WPN_H, encoding="utf-8").read()
    id_to_idx = {}
    for m in re.finditer(r'/\*\s*\[(\d+)\]\s+(\S+)\s+<-', txt):
        id_to_idx[m.group(2)] = int(m.group(1))
    return id_to_idx


def load_item_table():
    txt = open(ITEM_H, encoding="utf-8").read()
    # Match order of BT_ITEMS entries
    m_arr = re.search(r'BT_TABLE BtItem BT_ITEMS\[BT_NITEMS\] = \{(.*?)\n\};', txt, re.S)
    assert m_arr, "Could not find BT_ITEMS array"
    names = re.findall(r'BT_HOST_ONLY\("([^"]+)",\)', m_arr.group(1))
    name_to_idx = {}
    for idx, nm in enumerate(names):
        name_to_idx[nm] = idx
        name_to_idx["item_" + nm] = idx
    return name_to_idx


def pretty_name(slug):
    special = {
        "well_rounded": "Well-Rounded",
        "one_arm": "One-Armed",
        "arms_dealer": "Arms Dealer",
        "beast_master": "Beast Master",
    }
    if slug in special:
        return special[slug]
    return " ".join(w.capitalize() for w in slug.split("_"))


def c_str(s):
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'


def parse_character(res_path, is_dlc, wpn_map, item_map):
    df = resolve_res(res_path)
    assert df, f"Missing character file: {res_path}"
    txt = open(df, encoding="utf-8", errors="replace").read()
    ext = parse_ext_resources(txt)
    rf = parse_resource_fields(txt)

    slug = os.path.basename(os.path.dirname(df))
    cname = pretty_name(slug)

    # Stage portrait icon
    m_ic = re.search(r'ExtResource\(\s*(\d+)\s*\)', rf.get("icon", ""))
    icon_src = resolve_res(ext[int(m_ic.group(1))][0]) if m_ic else None
    if icon_src:
        os.makedirs(ASSET_DIR, exist_ok=True)
        shutil.copy2(icon_src, os.path.join(ASSET_DIR, f"{slug}.png"))

    # Parse selectable starting weapons
    sw_raw = rf.get("starting_weapons", "[]")
    sw_ids = []
    for eid_s in re.findall(r'ExtResource\(\s*(\d+)\s*\)', sw_raw):
        wres = ext[int(eid_s)][0]
        wf = resolve_res(wres)
        if not wf:
            continue
        wtxt = open(wf, encoding="utf-8", errors="replace").read()
        wm = re.search(r'my_id\s*=\s*"([^"]+)"', wtxt)
        if wm and wm.group(1) in wpn_map:
            wid = wpn_map[wm.group(1)]
            if wid not in sw_ids:
                sw_ids.append(wid)

    # Parse character fields
    ch = {
        "slug": slug,
        "name": cname,
        "is_dlc": 1 if is_dlc else 0,
        "base_stats": [0.0] * 19,
        "stat_gain_pct": [0.0] * 19,
        "start_weapons": sw_ids,
        "free_start_weapon": 0xFFFF,
        "start_items": [],
        "start_item_counts": [],
        "cursed_start_item": 0xFFFF,
        "weapon_slots": 6,
        "max_weapon_slots": 6,
        "weapon_slot_on_levelup": 0,
        "no_melee": 0,
        "no_ranged": 0,
        "max_melee": 24,
        "max_ranged": 24,
        "min_weapon_tier": 0,
        "max_weapon_tier": 3,
        "no_duplicate_weapons": 0,
        "all_weapons_count_for_sets": 0,
        "hp_shop": 0,
        "destroy_weapons": 0,
        "disable_locking": 0,
        "item_steals": 0,
        "guaranteed_bait_free": 0,
        "free_harpoon_gun": 0,
        "no_structures": 0,
        "max_turrets": 99,
        "group_structures": 0,
        "lose_hp_per_sec": 0,
        "no_heal": 0,
        "cant_attack_while_moving": 0,
        "gain_pct_gold_start_wave": 0,
        "level_upgrades_mod_pct": 0,
        "increase_material_value_pct": 0,
        "reload_on_gold_pickup": 0,
        "poisoned_fruit_pct": 0,
        "enemy_fruit_drops": 0,
        "dodge_cap": 60,
        "piercing": 0,
        "extra_projectiles": 0,
        "knockback_bonus": 0,
        "accuracy_mod": 0,
        "items_price_pct": 0,
        "weapons_price_pct": 0,
        "recycling_pct": 0,
        "pickup_range_pct": 0,
        "expl_dmg_pct": 0,
        "expl_size_pct": 0,
        "boss_dmg_pct": 0,
        "harvest_growth_pct": 0,
        "consumable_heal": 0,
        "xp_gain_pct": 0,
        "next_level_xp_pct": 0,
        "enemy_amount_pct": 0,
        "enemy_hp_pct": 0,
        "enemy_dmg_pct": 0,
        "enemy_spd_pct": 0,
        "gold_drops_pct": 0,
        "enemy_gold_drops_pct": 0,
        "extra_trees": 0,
        "extra_loot_aliens": 0,
        "min_weapons_in_shop": 0,
        "stronger_elites_on_kill": 0,
        "stronger_loot_aliens_on_kill": 0,
        "bonus_vs_burning_pct": 0,
        "curse_weapon_scale_pct": 0,
        "diver_ranged_mark_pct": 0,
        "dwarf_kill_thresh": 0,
        "pacifist_pct": 0,
        "cryptid_tree_gold": 0,
        "hiker_gold_steps": 0,
        "hiker_hp_steps": 0,
        "streamer_gold_pct": 0,
        "streamer_gold_cap": 0,
        "streamer_move_dmg": 0,
        "streamer_move_atkspd": 0,
        "speedy_still_armor": 0,
        "golem_low_atkspd": 0,
        "golem_low_spd": 0,
        "masochist_hit_dmg": 0,
        "cryptid_dodge_atkspd": 0,
        "bull_explode_hit": 0,
        "glutton_explode_fruit": 0,
        "chef_burn_explode_fruit": 0,
        "ogre_overkill_pct": 0,
        "lich_heal_dmg_pct": 0,
        "lucky_gold_dmg_pct": 0,
        "lucky_gold_chance": 0,
        "romantic_charm_hp_pct": 0,
        "romantic_charm_chance": 0,
        "druid_fruit_luck_chance": 0,
        "farmer_fullhp_harv": 0,
        "glutton_fullhp_expl": 0,
        "cyborg_half_wave_conv": 0,
        "demon_gold_to_hp": 0,
        "builder_convert_bonus_gold": 0,
        "beast_master_pets": 0,
        "apprentice_lvl": 0,
        "creature_lvl_curse": 0,
        "end_wave_stat": [255, 255],
        "end_wave_val": [0, 0],
        "captain_enemy_scale": 0,
        "class_bonus_set": 255,
        "class_bonus_stat": CB_NONE,
        "class_bonus_val": 0,
        "melee_range_bonus": 0,
        "naval_cursed_dmg_pct": 0,
        "links": [],  # list of (target, src_kind, src_extra, num, denom)
        "desc": [],   # list of (text, sign) sign: 1=pos, -1=neg, 0=neutral
    }

    def add_desc(line, sign=0):
        if len(ch["desc"]) < 8:
            ch["desc"].append((line[:55], sign))

    def add_link(tgt, sk, sex, num, den):
        if len(ch["links"]) < 6:
            ch["links"].append((tgt, sk, sex, num, den))

    # Parse every effect .tres referenced in effects = [...]
    eff_raw = rf.get("effects", "[]")
    for eid_s in re.findall(r'ExtResource\(\s*(\d+)\s*\)', eff_raw):
        eres = ext[int(eid_s)][0]
        ef = resolve_res(eres)
        assert ef, f"Missing effect {eres} for {slug}"
        etxt = open(ef, encoding="utf-8", errors="replace").read()
        eext = parse_ext_resources(etxt)
        efields = parse_resource_fields(etxt)
        msc = re.search(r'ExtResource\(\s*(\d+)\s*\)', efields.get("script", ""))
        sc = os.path.basename(eext[int(msc.group(1))][0]) if msc else "effect.gd"
        key = efields.get("key", "").strip('"')
        ck = efields.get("custom_key", "").strip('"')
        tk = efields.get("text_key", "").strip('"')
        val_s = efields.get("value", "0")
        try:
            val = float(val_s)
        except ValueError:
            val = 0.0
        ival = int(round(val))

        if sc == "stat_gains_modification_effect.gd":
            disp = efields.get("stat_displayed", "").strip('"')
            mods = re.findall(r'"([^"]+)"', efields.get("stats_modified", ""))
            for ms in mods:
                if ms in STAT_MAP:
                    ch["stat_gain_pct"][STAT_MAP[ms]] += val
            lbl = STAT_NAMES[STAT_MAP[disp]] if disp in STAT_MAP else ("Damage" if disp == "stat_damage" else disp.replace("stat_", "").title())
            add_desc(f"{ival:+d}% {lbl} modifications", 1 if ival > 0 else -1)

        elif sc == "class_bonus_effect.gd":
            sid = efields.get("set_id", "").strip('"')
            sname = efields.get("stat_name", "").strip('"')
            if sid in SET_MAP:
                ch["class_bonus_set"] = SET_MAP[sid]
            if sname == "attack_speed_mod":
                ch["class_bonus_stat"] = CB_ATK_SPD
                slbl = "% Atk Speed"
            elif sname == "max_range":
                ch["class_bonus_stat"] = CB_RANGE
                slbl = "Range"
            elif sname == "stat_percent_damage":
                ch["class_bonus_stat"] = CB_PCT_DMG
                slbl = "% Damage"
            elif sname == "damage":
                ch["class_bonus_stat"] = CB_FLAT_DMG
                slbl = "Damage"
            elif sname == "lifesteal":
                ch["class_bonus_stat"] = CB_LIFESTEAL
                slbl = "% Lifesteal"
            elif sname == "crit_damage":
                ch["class_bonus_stat"] = CB_CRIT_DMG
                slbl = "% Crit Damage"
            else:
                slbl = sname
            ch["class_bonus_val"] = ival
            set_disp = sid.replace("set_", "").capitalize()
            add_desc(f"{ival:+d} {slbl} with {set_disp} weapons", 1)

        elif sc == "weapon_type_bonus_effect.gd":
            ch["melee_range_bonus"] = ival
            add_desc(f"+{ival} Range with Melee weapons", 1)

        elif sc == "convert_stat_effect.gd":
            if ck == "convert_stats_end_of_wave":
                ch["demon_gold_to_hp"] = 1
                add_desc("50% unspent Materials -> +1 Max HP / 13 Mat", 1)
            elif ck == "convert_stats_half_wave":
                ch["cyborg_half_wave_conv"] = 1
                add_desc("Halfway: 100% Ranged Dmg -> 2x Engineering", 0)

        elif sc == "item_exploding_effect.gd":
            if key == "explode_on_hit":
                ch["bull_explode_hit"] = 1
                add_desc("Explode for massive AoE dmg when hit", 1)
            elif key == "explode_on_consumable":
                ch["glutton_explode_fruit"] = 1
                add_desc("Fruits explode on pickup for AoE damage", 1)
            elif key == "explode_on_overkill":
                ch["ogre_overkill_pct"] = ival
                add_desc(f"Melee overkill explodes for {ival}% excess dmg", 1)

        elif sc == "chance_stat_damage_effect.gd":
            chance = int(round(float(efields.get("chance", "100"))))
            if ck == "dmg_when_heal":
                ch["lich_heal_dmg_pct"] = ival
                add_desc(f"Healing blasts a random foe for {ival}% Max HP", 1)
            elif ck == "dmg_when_pickup_gold":
                ch["lucky_gold_dmg_pct"] = ival
                ch["lucky_gold_chance"] = chance
                add_desc(f"{chance}% on Mat pickup: zap foe for {ival}% Luck", 1)

        elif sc == "charm_effect.gd":
            v2 = int(round(float(efields.get("value2", "25"))))
            ch["romantic_charm_hp_pct"] = ival
            ch["romantic_charm_chance"] = v2
            add_desc(f"{v2}% chance to Charm foes below {ival}% HP", 1)

        elif sc == "double_value_effect.gd":
            v2 = int(round(float(efields.get("value2", "1"))))
            if ck == "temp_stats_while_not_moving" and key == "percent_materials":
                ch["streamer_gold_pct"] = ival
                ch["streamer_gold_cap"] = v2
                add_desc(f"Stand still: +{ival}% Mat/sec (max +{v2}/s)", 1)
            elif ck == "stats_on_fruit" and key == "stat_luck":
                ch["druid_fruit_luck_chance"] = v2
                add_desc(f"{v2}% chance for +1 permanent Luck on fruit", 1)
            elif ck == "gain_stat_when_attack_killed_enemies" and key == "stat_engineering":
                ch["dwarf_kill_thresh"] = v2
                add_desc(f"+1 Engineering when 1 attack kills {v2}+ foes", 1)
            elif ck == "gain_stat_for_every_step_after_equip" and key == "gold":
                ch["hiker_gold_steps"] = v2
                add_desc(f"+{ival} Materials every {v2} steps walked", 1)
            elif ck == "gain_stat_for_every_step_after_equip" and key == "stat_max_hp":
                ch["hiker_hp_steps"] = v2
                add_desc(f"+{ival} permanent Max HP every {v2} steps", 1)

        elif sc == "item_exploding_and_burn_effect.gd":
            ch["chef_burn_explode_fruit"] = 1
            add_desc("Fruits explode & ignite nearby enemies", 1)

        elif sc == "percent_damage_effect.gd":
            ch["diver_ranged_mark_pct"] = ival
            add_desc(f"Ranged hits mark foes: +{ival}% Melee dmg (3s)", 1)

        elif sc == "effect_with_sub_effects.gd":
            if key == "convert_bonus_gold":
                ch["builder_convert_bonus_gold"] = ival
                add_desc("Uncollected mats upgrade Builder Turret!", 1)

        elif sc == "gain_stat_for_every_stat_effect.gd":
            ss = efields.get("stat_scaled", "").strip('"')
            nb = int(round(float(efields.get("nb_stat_scaled", "1"))))
            tgt = STAT_MAP.get(key, TGT_EXPL_SIZE if key == "explosion_size"
                               else (TGT_STRUCT_ATKSPD if key == "structure_attack_speed"
                                     else (TGT_XP_GAIN if key == "xp_gain" else 255)))
            tgt_lbl = STAT_NAMES[tgt] if tgt < 19 else (
                "% Expl Size" if tgt == TGT_EXPL_SIZE else (
                    "% Struct Atk Spd" if tgt == TGT_STRUCT_ATKSPD else "% XP Gain"))
            if ss in STAT_MAP:
                add_link(tgt, LINK_STAT, STAT_MAP[ss], ival, nb)
                add_desc(f"{ival:+d} {tgt_lbl} per {nb} {STAT_NAMES[STAT_MAP[ss]]}", 1 if ival > 0 else -1)
            elif ss == "materials":
                add_link(tgt, LINK_MATERIALS, 0, ival, nb)
                add_desc(f"{ival:+d} {tgt_lbl} per {nb} Materials held", 1 if ival > 0 else -1)
            elif ss == "percent_player_missing_health":
                add_link(tgt, LINK_MISSING_HP, 0, ival, nb)
                add_desc(f"{ival:+d} {tgt_lbl} per {nb}% missing HP", 1 if ival > 0 else -1)
            elif ss == "living_tree":
                add_link(tgt, LINK_LIVING_TREES, 0, ival, nb)
                add_desc(f"{ival:+d} {tgt_lbl} per living Tree", 1)
            elif ss == "structure":
                add_link(tgt, LINK_STRUCTURES, 0, ival, nb)
                add_desc(f"{ival:+d} {tgt_lbl} per Structure owned", 1)
            elif ss == "free_weapon_slots":
                add_link(tgt, LINK_FREE_SLOTS, 0, ival, nb)
                add_desc(f"+{ival}% XP Gain per empty weapon slot", 1)
            elif ss == "legendary_item":
                add_link(tgt, LINK_T4_ITEMS, 0, ival, nb)
                add_desc(f"{ival:+d} {tgt_lbl} per Tier IV item", 1)
            elif ss == "common_item":
                add_link(tgt, LINK_T1_ITEMS, 0, ival, nb)
                add_desc(f"{ival:+d} {tgt_lbl} per Tier I item", 1 if ival > 0 else -1)
            elif ss == "different_item":
                add_link(tgt, LINK_DIFF_ITEMS, 0, ival, nb)
                add_desc(f"+{ival}% XP Gain per unique item", 1)
            elif ss == "duplicate_item":
                add_link(tgt, LINK_DUP_ITEMS, 0, ival, nb)
                add_desc(f"{ival:+d}% Damage per duplicate item", -1)
            elif ss == "item_bait":
                add_link(tgt, LINK_BAITS, 0, ival, nb)
                add_desc(f"+{ival} Harvesting per Bait bought", 1)
            elif ss == "pet":
                add_link(tgt, LINK_PETS, 0, ival, nb)
                add_desc(f"+{ival}% Speed per Pet owned", 1)
            else:
                raise RuntimeError(f"Unhandled link stat_scaled={ss} for {slug}")

        else:
            # Standard effect.gd (including custom_key hooks)
            if ck == "unique_weapon_effects":
                add_link(STAT_MAP[key], LINK_UNIQUE_WPNS, 0, ival, 1)
                add_desc(f"+{ival}% Atk Speed per unique weapon held", 1)
            elif ck == "additional_weapon_effects":
                add_link(STAT_MAP[key], LINK_EXTRA_WPNS, 0, ival, 1)
                add_desc(f"{ival:+d}% Damage per weapon equipped", -1)
            elif ck == "tier_iv_weapon_effects":
                add_link(STAT_MAP[key], LINK_T4_WPNS, 0, ival, 1)
                add_desc(f"+{ival}% {STAT_NAMES[STAT_MAP[key]]} per Tier IV weapon", 1)
            elif ck == "tier_i_weapon_effects":
                add_link(STAT_MAP[key], LINK_T1_WPNS, 0, ival, 1)
                add_desc(f"{ival:+d}% {STAT_NAMES[STAT_MAP[key]]} per Tier I weapon", -1)
            elif ck == "guaranteed_shop_items" and key == "item_bait":
                ch["guaranteed_bait_free"] = 1
                add_desc("1 free Bait guaranteed in every Shop", 1)
            elif ck == "weapon_scaling_stats" and key == "stat_curse":
                ch["curse_weapon_scale_pct"] = ival
                add_desc(f"All weapons scale with +{ival}% Curse", 1)
            elif key == "min_weapon_tier":
                ch["min_weapon_tier"] = ival
                add_desc(f"Can only equip Tier {ival + 1}+ weapons", 1)
            elif key == "max_weapon_tier":
                ch["max_weapon_tier"] = ival
                add_desc(f"Cannot equip weapons above Tier {ival + 1}", -1)
            elif key == "pacifist":
                ch["pacifist_pct"] = ival
                add_desc(f"+{ival / 100.0:.2f} Mat & XP per living foe at wave end", 1)
            elif ck == "starting_weapon":
                if key in wpn_map:
                    ch["free_start_weapon"] = wpn_map[key]
                    add_desc(f"Starts with {pretty_name(key.replace('weapon_', '').rsplit('_', 1)[0])}", 1)
            elif ck in ("starting_item", "cursed_starting_item"):
                if key in item_map:
                    iid = item_map[key]
                    ch["start_items"].append(iid)
                    ch["start_item_counts"].append(max(1, ival))
                    if ck == "cursed_starting_item":
                        ch["cursed_start_item"] = iid
                    add_desc(f"Starts with {max(1, ival)}x {'Cursed ' if ck == 'cursed_starting_item' else ''}{pretty_name(key.replace('item_', ''))}", 1)
            elif ck == "stats_on_level_up":
                if slug == "apprentice":
                    ch["apprentice_lvl"] = 1
                elif slug == "creature" and key == "stat_curse":
                    ch["creature_lvl_curse"] = ival
                    add_desc(f"+{ival} Curse every Level-Up", 0)
            elif ck == "stats_end_of_wave":
                if key == "enemy_health" or key == "enemy_damage":
                    ch["captain_enemy_scale"] = ival
                    if key == "enemy_health":
                        add_desc(f"Enemies gain +{ival}% HP & Dmg each wave", -1)
                elif key in STAT_MAP or key == "xp_gain":
                    sid = STAT_MAP[key] if key in STAT_MAP else TGT_XP_GAIN
                    slot = 0 if ch["end_wave_stat"][0] == 255 else 1
                    ch["end_wave_stat"][slot] = sid
                    ch["end_wave_val"][slot] = ival
                    lbl = STAT_NAMES[sid] if sid < 19 else "% XP Gain"
                    add_desc(f"{ival:+d} {lbl} at end of every wave", 1 if ival > 0 else -1)
            elif ck == "temp_stats_on_dodge":
                ch["cryptid_dodge_atkspd"] = ival
                add_desc(f"+{ival}% Atk Speed until wave end on Dodge", 1)
            elif ck == "temp_stats_on_hit":
                ch["masochist_hit_dmg"] = ival
                add_desc(f"+{ival}% Damage until wave end when hit", 1)
            elif ck == "temp_stats_while_not_moving":
                ch["speedy_still_armor"] = ival
                add_desc(f"{ival:+d} Armor while standing still", -1)
            elif ck == "temp_stats_while_moving":
                if key == "stat_percent_damage":
                    ch["streamer_move_dmg"] = ival
                elif key == "stat_attack_speed":
                    ch["streamer_move_atkspd"] = ival
                add_desc(f"+{ival}% {STAT_NAMES[STAT_MAP[key]]} while moving", 1)
            elif ck == "stats_below_half_health":
                if key == "stat_attack_speed":
                    ch["golem_low_atkspd"] = ival
                elif key == "stat_speed":
                    ch["golem_low_spd"] = ival
                add_desc(f"+{ival}% {STAT_NAMES[STAT_MAP[key]]} below 50% HP", 1)
            elif ck == "consumable_stats_while_max":
                if key == "stat_harvesting":
                    ch["farmer_fullhp_harv"] = ival
                    add_desc(f"+{ival} Harvesting picking fruit at full HP", 1)
                elif key == "explosion_damage":
                    ch["glutton_fullhp_expl"] = ival
                    add_desc(f"+{ival}% Expl Dmg picking fruit at full HP", 1)
            elif ck == "specific_items_price":
                if key == "item_bait":
                    ch["guaranteed_bait_free"] = 1
                elif key == "weapon_harpoon_gun":
                    ch["free_harpoon_gun"] = 1
                    add_desc("Harpoon Guns are FREE in Shop", 1)
            elif ck == "bonus_weapon_class_damage_against_cursed_enemies":
                ch["naval_cursed_dmg_pct"] = ival
                add_desc(f"+{ival}% Naval weapon dmg vs Cursed foes", 1)
            elif ck == "remove_shop_items":
                if key == "structure":
                    ch["no_structures"] = 1
                    add_desc("Structures do not appear in Shop", -1)
            elif key in STAT_MAP:
                ch["base_stats"][STAT_MAP[key]] += val
                add_desc(f"{ival:+d} {STAT_NAMES[STAT_MAP[key]]}", 1 if ival > 0 else -1)
            elif key == "weapon_slot":
                if ival == 0:
                    ch["weapon_slots"] = 0
                    ch["max_weapon_slots"] = 0
                    add_desc("Cannot equip weapons", -1)
                elif ival < 0:
                    ch["weapon_slots"] = max(1, 6 + ival)
                    if ch["max_weapon_slots"] == 6:
                        ch["max_weapon_slots"] = ch["weapon_slots"]
                    add_desc(f"Starts with only {ch['weapon_slots']} weapon slot", -1)
                else:
                    ch["weapon_slots"] = ival
                    ch["max_weapon_slots"] = ival
                    add_desc(f"Can equip up to {ival} weapons!", 1)
            elif key == "weapon_slot_upgrades":
                ch["weapon_slot_on_levelup"] = 1
                ch["max_weapon_slots"] = ival
                add_desc(f"+1 weapon slot per Level-Up (up to {ival}!)", 1)
            elif key == "hp_shop":
                ch["hp_shop"] = 1
                add_desc("Buy shop items with Max HP instead of Gold", 0)
            elif key == "destroy_weapons":
                ch["destroy_weapons"] = 1
                add_desc("All weapons destroyed at end of wave!", -1)
            elif key == "no_melee_weapons":
                ch["no_melee"] = 1
                add_desc("Cannot equip Melee weapons", -1)
            elif key == "no_ranged_weapons":
                ch["no_ranged"] = 1
                add_desc("Cannot equip Ranged weapons", -1)
            elif key == "max_melee_weapons":
                ch["max_melee"] = ival
                add_desc(f"Max {ival} Melee & {ival} Ranged weapons", 0)
            elif key == "max_ranged_weapons":
                ch["max_ranged"] = ival
            elif key == "no_duplicate_weapons":
                ch["no_duplicate_weapons"] = 1
                add_desc("Cannot equip duplicate weapons", -1)
            elif key == "all_weapons_count_for_sets":
                ch["all_weapons_count_for_sets"] = 1
                add_desc("All weapons count toward every Weapon Set!", 1)
            elif key == "can_attack_while_moving":
                ch["cant_attack_while_moving"] = 1
                add_desc("Can ONLY attack while standing still!", -1)
            elif key == "lose_hp_per_second":
                ch["lose_hp_per_sec"] = ival
                add_desc(f"Take {ival} non-lethal damage per second", -1)
            elif key == "no_heal":
                ch["no_heal"] = 1
                add_desc("Cannot heal during waves", -1)
            elif key == "disable_item_locking":
                ch["disable_locking"] = 1
            elif key == "item_steals":
                ch["item_steals"] = ival
                add_desc("Steal 1 shop item FREE -> spawns an Elite!", 1)
            elif key == "stronger_elites_on_kill":
                ch["stronger_elites_on_kill"] = ival
            elif key == "stronger_loot_aliens_on_kill":
                ch["stronger_loot_aliens_on_kill"] = ival
            elif key == "dodge_cap":
                ch["dodge_cap"] = ival
                add_desc(f"Dodge cap set to {ival}%", 1 if ival > 60 else -1)
            elif key == "piercing":
                ch["piercing"] += ival
                add_desc(f"+{ival} Projectile Piercing", 1)
            elif key == "projectiles":
                ch["extra_projectiles"] += ival
                add_desc(f"+{ival} Projectiles per ranged shot!", 1)
            elif key == "knockback":
                ch["knockback_bonus"] += ival
                add_desc(f"+{ival} Knockback", 1)
            elif key == "accuracy":
                ch["accuracy_mod"] += ival
                add_desc(f"{ival:+d}% Accuracy", -1)
            elif key == "items_price":
                ch["items_price_pct"] += ival
                add_desc(f"{ival:+d}% Item Price", 1 if ival < 0 else -1)
            elif key == "weapons_price":
                ch["weapons_price_pct"] += ival
                add_desc(f"{ival:+d}% Weapon Price", 1 if ival < 0 else -1)
            elif key == "recycling_gains":
                ch["recycling_pct"] += ival
                add_desc(f"+{ival}% Recycling Gains", 1)
            elif key == "pickup_range":
                ch["pickup_range_pct"] += ival
                add_desc(f"{ival:+d}% Pickup Range", 1 if ival > 0 else -1)
            elif key == "explosion_damage":
                ch["expl_dmg_pct"] += ival
                add_desc(f"+{ival}% Explosion Damage", 1)
            elif key == "damage_against_bosses":
                ch["boss_dmg_pct"] += ival
                add_desc(f"+{ival}% Damage vs Bosses & Elites", 1)
            elif key == "harvesting_growth":
                ch["harvest_growth_pct"] += ival
                add_desc(f"+{ival}% Harvesting growth at wave end", 1)
            elif key == "consumable_heal":
                ch["consumable_heal"] += ival
                add_desc(f"{ival:+d} HP recovered from Fruits", 1 if ival > 0 else -1)
            elif key == "xp_gain":
                ch["xp_gain_pct"] += ival
                add_desc(f"{ival:+d}% XP Gain", 1 if ival > 0 else -1)
            elif key == "next_level_xp_needed":
                ch["next_level_xp_pct"] += ival
                add_desc(f"{ival:+d}% XP needed to level up", 1 if ival < 0 else -1)
            elif key == "number_of_enemies":
                ch["enemy_amount_pct"] += ival
                add_desc(f"{ival:+d}% Enemies", 0)
            elif key == "enemy_health":
                ch["enemy_hp_pct"] += ival
                add_desc(f"{ival:+d}% Enemy HP", -1 if ival > 0 else 1)
            elif key == "enemy_damage":
                ch["enemy_dmg_pct"] += ival
                add_desc(f"{ival:+d}% Enemy Damage", -1 if ival > 0 else 1)
            elif key == "enemy_speed":
                ch["enemy_spd_pct"] += ival
                add_desc(f"{ival:+d}% Enemy Speed", -1 if ival > 0 else 1)
            elif key == "gold_drops":
                ch["gold_drops_pct"] += ival
                add_desc(f"{ival:+d}% Material drops", 1 if ival > 0 else -1)
            elif key == "enemy_gold_drops":
                ch["enemy_gold_drops_pct"] += ival
                add_desc(f"{ival:+d}% Material drops from enemies", -1)
            elif key == "trees":
                ch["extra_trees"] += ival
                add_desc(f"+{ival} more Trees spawn each wave", 1)
            elif key == "extra_loot_aliens":
                ch["extra_loot_aliens"] += ival
                add_desc(f"+{ival} Loot Aliens spawn every wave", 1)
            elif key == "minimum_weapons_in_shop":
                ch["min_weapons_in_shop"] = max(ch["min_weapons_in_shop"], ival)
            elif key == "gain_pct_gold_start_wave":
                ch["gain_pct_gold_start_wave"] = ival
                add_desc("All unspent Materials lost at wave start!", -1)
            elif key == "level_upgrades_modifications":
                ch["level_upgrades_mod_pct"] = ival
                add_desc(f"+{ival}% Level-Up stat upgrade values!", 1)
            elif key == "increase_material_value":
                ch["increase_material_value_pct"] = ival
                add_desc(f"+{ival}% Material value", 1)
            elif key == "reload_when_pickup_gold":
                ch["reload_on_gold_pickup"] = 1
                add_desc("Picking up Materials instantly reloads weapons!", 1)
            elif key == "poisoned_fruit":
                ch["poisoned_fruit_pct"] = ival
                add_desc(f"{ival}% of Fruits are poisoned (-1 HP)", -1)
            elif key == "enemy_fruit_drops":
                ch["enemy_fruit_drops"] = ival
                add_desc(f"Enemies drop +{ival}% more Fruits", 1)
            elif key == "cryptid":
                ch["cryptid_tree_gold"] = ival
                add_desc(f"+{ival} Gold & XP per living Tree at wave end", 1)
            elif key == "group_structures":
                ch["group_structures"] = 1
                add_desc("Structures spawn grouped near center", 1)
            elif key == "max_turret_count":
                ch["max_turrets"] = ival
            elif key == "beast_master_effect":
                ch["beast_master_pets"] = 1
                add_desc("Pets dash into foes & collect Materials!", 1)
            elif key == "bonus_non_elemental_damage_against_burning_targets":
                ch["bonus_vs_burning_pct"] = ival
                add_desc(f"+{ival}% non-elemental dmg vs Burning foes", 1)

    if slug == "apprentice":
        add_desc("Level-Up: +2 Melee, +1 Ranged/Elem/Eng", 1)
        add_desc("Level-Up: -2 Max HP", -1)

    # Ensure free_start_weapon is also included if start_weapons is empty (e.g. Cyborg)
    if ch["free_start_weapon"] != 0xFFFF and not ch["start_weapons"]:
        ch["start_weapons"] = [ch["free_start_weapon"]]

    return ch


def main():
    wpn_map = load_weapon_table()
    item_map = load_item_table()
    print(f"Loaded {len(wpn_map)} weapons and {len(item_map)} item keys.")

    char_paths = []
    for fp, is_dlc in [
        (os.path.join(BASE_ROOT, "singletons/item_service.tscn"), False),
        (os.path.join(DLC_ROOT, "dlcs/dlc_1/dlc_data.tres"), True),
    ]:
        txt = open(fp, encoding="utf-8", errors="replace").read()
        ext = parse_ext_resources(txt)
        m = re.search(r'^characters\s*=\s*\[(.*?)\]', txt, re.M | re.S)
        assert m, f"No characters array in {fp}"
        for eid_s in re.findall(r'ExtResource\(\s*(\d+)\s*\)', m.group(1)):
            char_paths.append((ext[int(eid_s)][0], is_dlc))

    chars = [parse_character(rp, dlc, wpn_map, item_map) for rp, dlc in char_paths]
    print(f"Extracted {len(chars)} characters (49 base + 14 DLC).")

    # Flatten start_weapons & start_items arrays
    all_sw = []
    all_si = []
    all_sic = []
    for ch in chars:
        ch["sw_off"] = len(all_sw)
        ch["sw_cnt"] = len(ch["start_weapons"])
        all_sw.extend(ch["start_weapons"])
        ch["si_off"] = len(all_si)
        ch["si_cnt"] = len(ch["start_items"])
        all_si.extend(ch["start_items"])
        all_sic.extend(ch["start_item_counts"])

    lines = []
    lines.append("/* Auto-generated by extract_web_characters.py from all 63 retail Brotato .tres files. */")
    lines.append("#pragma once")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f"#define WEB_NCHARS {len(chars)}")
    lines.append("#define WEB_CHAR_WELL_ROUNDED 0")
    demon_idx = next(i for i, c in enumerate(chars) if c["slug"] == "demon")
    lines.append(f"#define WEB_CHAR_DEMON {demon_idx}")
    lines.append("")
    lines.append("enum WebLinkSrc : uint8_t {")
    lines.append("    WLINK_NONE = 0, WLINK_STAT = 1, WLINK_MATERIALS = 2, WLINK_MISSING_HP = 3,")
    lines.append("    WLINK_LIVING_TREES = 4, WLINK_STRUCTURES = 5, WLINK_UNIQUE_WPNS = 6, WLINK_EXTRA_WPNS = 7,")
    lines.append("    WLINK_FREE_SLOTS = 8, WLINK_T4_WPNS = 9, WLINK_T1_WPNS = 10, WLINK_T4_ITEMS = 11,")
    lines.append("    WLINK_T1_ITEMS = 12, WLINK_DIFF_ITEMS = 13, WLINK_DUP_ITEMS = 14, WLINK_BAITS = 15, WLINK_PETS = 16")
    lines.append("};")
    lines.append("enum WebLinkExtraTgt : uint8_t { WTGT_EXPL_SIZE = 19, WTGT_STRUCT_ATKSPD = 20, WTGT_XP_GAIN = 21 };")
    lines.append("enum WebClassBonusStat : uint8_t { WCB_NONE = 0, WCB_ATK_SPD = 1, WCB_RANGE = 2, WCB_PCT_DMG = 3, WCB_FLAT_DMG = 4, WCB_LIFESTEAL = 5, WCB_CRIT_DMG = 6 };")
    lines.append("")
    lines.append("struct WebCharLink { uint8_t target; uint8_t src; uint8_t extra; int16_t num; int16_t denom; };")
    lines.append("")
    lines.append("struct WebCharDef {")
    lines.append("    const char* slug;")
    lines.append("    const char* name;")
    lines.append("    uint8_t is_dlc;")
    lines.append("    float base_stats[19];")
    lines.append("    float stat_gain_pct[19];")
    lines.append("    uint16_t sw_off, sw_cnt, free_start_weapon;")
    lines.append("    uint16_t si_off, si_cnt, cursed_start_item;")
    lines.append("    uint8_t weapon_slots, max_weapon_slots, weapon_slot_on_levelup;")
    lines.append("    uint8_t no_melee, no_ranged, max_melee, max_ranged, min_weapon_tier, max_weapon_tier;")
    lines.append("    uint8_t no_duplicate_weapons, all_weapons_count_for_sets, hp_shop, destroy_weapons;")
    lines.append("    uint8_t disable_locking, item_steals, guaranteed_bait_free, free_harpoon_gun;")
    lines.append("    uint8_t no_structures, max_turrets, group_structures, lose_hp_per_sec, no_heal, cant_attack_while_moving;")
    lines.append("    int16_t gain_pct_gold_start_wave, level_upgrades_mod_pct, increase_material_value_pct;")
    lines.append("    uint8_t reload_on_gold_pickup, poisoned_fruit_pct, enemy_fruit_drops, dodge_cap;")
    lines.append("    int16_t piercing, extra_projectiles, knockback_bonus, accuracy_mod;")
    lines.append("    int16_t items_price_pct, weapons_price_pct, recycling_pct, pickup_range_pct;")
    lines.append("    int16_t expl_dmg_pct, expl_size_pct, boss_dmg_pct, harvest_growth_pct;")
    lines.append("    int16_t consumable_heal, xp_gain_pct, next_level_xp_pct;")
    lines.append("    int16_t enemy_amount_pct, enemy_hp_pct, enemy_dmg_pct, enemy_spd_pct;")
    lines.append("    int16_t gold_drops_pct, enemy_gold_drops_pct, extra_trees, extra_loot_aliens, min_weapons_in_shop;")
    lines.append("    int16_t stronger_elites_on_kill, stronger_loot_aliens_on_kill, bonus_vs_burning_pct;")
    lines.append("    int16_t curse_weapon_scale_pct, diver_ranged_mark_pct, dwarf_kill_thresh, pacifist_pct;")
    lines.append("    int16_t cryptid_tree_gold, hiker_gold_steps, hiker_hp_steps;")
    lines.append("    int16_t streamer_gold_pct, streamer_gold_cap, streamer_move_dmg, streamer_move_atkspd;")
    lines.append("    int16_t speedy_still_armor, golem_low_atkspd, golem_low_spd, masochist_hit_dmg, cryptid_dodge_atkspd;")
    lines.append("    uint8_t bull_explode_hit, glutton_explode_fruit, chef_burn_explode_fruit;")
    lines.append("    int16_t ogre_overkill_pct, lich_heal_dmg_pct, lucky_gold_dmg_pct, lucky_gold_chance;")
    lines.append("    int16_t romantic_charm_hp_pct, romantic_charm_chance, druid_fruit_luck_chance;")
    lines.append("    int16_t farmer_fullhp_harv, glutton_fullhp_expl;")
    lines.append("    uint8_t cyborg_half_wave_conv, demon_gold_to_hp, builder_convert_bonus_gold, beast_master_pets;")
    lines.append("    uint8_t apprentice_lvl, creature_lvl_curse, end_wave_stat[2];")
    lines.append("    int16_t end_wave_val[2], captain_enemy_scale;")
    lines.append("    uint8_t class_bonus_set, class_bonus_stat;")
    lines.append("    int16_t class_bonus_val, melee_range_bonus, naval_cursed_dmg_pct;")
    lines.append("    uint8_t n_links;")
    lines.append("    WebCharLink links[6];")
    lines.append("    uint8_t n_desc;")
    lines.append("    int8_t desc_sign[8];")
    lines.append("    const char* desc[8];")
    lines.append("};")
    lines.append("")
    lines.append(f"static const uint16_t WEB_CHAR_START_WPNS[{max(1, len(all_sw))}] = {{")
    lines.append("    " + ", ".join(str(x) for x in (all_sw or [0])))
    lines.append("};")
    lines.append(f"static const uint16_t WEB_CHAR_START_ITEMS[{max(1, len(all_si))}] = {{")
    lines.append("    " + ", ".join(str(x) for x in (all_si or [0])))
    lines.append("};")
    lines.append(f"static const uint8_t WEB_CHAR_START_ITEM_CNT[{max(1, len(all_sic))}] = {{")
    lines.append("    " + ", ".join(str(x) for x in (all_sic or [0])))
    lines.append("};")
    lines.append("")
    lines.append(f"static const WebCharDef WEB_CHARS[WEB_NCHARS] = {{")
    for idx, ch in enumerate(chars):
        bs = ", ".join(f"{v:.1f}f" for v in ch["base_stats"])
        sg = ", ".join(f"{v:.1f}f" for v in ch["stat_gain_pct"])
        lks = ch["links"] + [(0, 0, 0, 0, 1)] * (6 - len(ch["links"]))
        lk_s = ", ".join(f"{{{a},{b},{c},{d},{e}}}" for (a, b, c, d, e) in lks)
        ds = ch["desc"] + [("", 0)] * (8 - len(ch["desc"]))
        ds_signs = ", ".join(str(x[1]) for x in ds)
        ds_txts = ", ".join(c_str(x[0]) for x in ds)
        lines.append(f"  {{ /* [{idx}] {ch['slug']} */")
        lines.append(f"    {c_str(ch['slug'])}, {c_str(ch['name'])}, {ch['is_dlc']},")
        lines.append(f"    {{{bs}}},")
        lines.append(f"    {{{sg}}},")
        lines.append(f"    {ch['sw_off']}, {ch['sw_cnt']}, {ch['free_start_weapon']}u,")
        lines.append(f"    {ch['si_off']}, {ch['si_cnt']}, {ch['cursed_start_item']}u,")
        lines.append(f"    {ch['weapon_slots']}, {ch['max_weapon_slots']}, {ch['weapon_slot_on_levelup']},")
        lines.append(f"    {ch['no_melee']}, {ch['no_ranged']}, {ch['max_melee']}, {ch['max_ranged']}, {ch['min_weapon_tier']}, {ch['max_weapon_tier']},")
        lines.append(f"    {ch['no_duplicate_weapons']}, {ch['all_weapons_count_for_sets']}, {ch['hp_shop']}, {ch['destroy_weapons']},")
        lines.append(f"    {ch['disable_locking']}, {ch['item_steals']}, {ch['guaranteed_bait_free']}, {ch['free_harpoon_gun']},")
        lines.append(f"    {ch['no_structures']}, {ch['max_turrets']}, {ch['group_structures']}, {ch['lose_hp_per_sec']}, {ch['no_heal']}, {ch['cant_attack_while_moving']},")
        lines.append(f"    {ch['gain_pct_gold_start_wave']}, {ch['level_upgrades_mod_pct']}, {ch['increase_material_value_pct']},")
        lines.append(f"    {ch['reload_on_gold_pickup']}, {ch['poisoned_fruit_pct']}, {ch['enemy_fruit_drops']}, {ch['dodge_cap']},")
        lines.append(f"    {ch['piercing']}, {ch['extra_projectiles']}, {ch['knockback_bonus']}, {ch['accuracy_mod']},")
        lines.append(f"    {ch['items_price_pct']}, {ch['weapons_price_pct']}, {ch['recycling_pct']}, {ch['pickup_range_pct']},")
        lines.append(f"    {ch['expl_dmg_pct']}, {ch['expl_size_pct']}, {ch['boss_dmg_pct']}, {ch['harvest_growth_pct']},")
        lines.append(f"    {ch['consumable_heal']}, {ch['xp_gain_pct']}, {ch['next_level_xp_pct']},")
        lines.append(f"    {ch['enemy_amount_pct']}, {ch['enemy_hp_pct']}, {ch['enemy_dmg_pct']}, {ch['enemy_spd_pct']},")
        lines.append(f"    {ch['gold_drops_pct']}, {ch['enemy_gold_drops_pct']}, {ch['extra_trees']}, {ch['extra_loot_aliens']}, {ch['min_weapons_in_shop']},")
        lines.append(f"    {ch['stronger_elites_on_kill']}, {ch['stronger_loot_aliens_on_kill']}, {ch['bonus_vs_burning_pct']},")
        lines.append(f"    {ch['curse_weapon_scale_pct']}, {ch['diver_ranged_mark_pct']}, {ch['dwarf_kill_thresh']}, {ch['pacifist_pct']},")
        lines.append(f"    {ch['cryptid_tree_gold']}, {ch['hiker_gold_steps']}, {ch['hiker_hp_steps']},")
        lines.append(f"    {ch['streamer_gold_pct']}, {ch['streamer_gold_cap']}, {ch['streamer_move_dmg']}, {ch['streamer_move_atkspd']},")
        lines.append(f"    {ch['speedy_still_armor']}, {ch['golem_low_atkspd']}, {ch['golem_low_spd']}, {ch['masochist_hit_dmg']}, {ch['cryptid_dodge_atkspd']},")
        lines.append(f"    {ch['bull_explode_hit']}, {ch['glutton_explode_fruit']}, {ch['chef_burn_explode_fruit']},")
        lines.append(f"    {ch['ogre_overkill_pct']}, {ch['lich_heal_dmg_pct']}, {ch['lucky_gold_dmg_pct']}, {ch['lucky_gold_chance']},")
        lines.append(f"    {ch['romantic_charm_hp_pct']}, {ch['romantic_charm_chance']}, {ch['druid_fruit_luck_chance']},")
        lines.append(f"    {ch['farmer_fullhp_harv']}, {ch['glutton_fullhp_expl']},")
        lines.append(f"    {ch['cyborg_half_wave_conv']}, {ch['demon_gold_to_hp']}, {ch['builder_convert_bonus_gold']}, {ch['beast_master_pets']},")
        lines.append(f"    {ch['apprentice_lvl']}, {ch['creature_lvl_curse']}, {{{ch['end_wave_stat'][0]}, {ch['end_wave_stat'][1]}}},")
        lines.append(f"    {{{ch['end_wave_val'][0]}, {ch['end_wave_val'][1]}}}, {ch['captain_enemy_scale']},")
        lines.append(f"    {ch['class_bonus_set']}, {ch['class_bonus_stat']},")
        lines.append(f"    {ch['class_bonus_val']}, {ch['melee_range_bonus']}, {ch['naval_cursed_dmg_pct']},")
        lines.append(f"    {len(ch['links'])}, {{{lk_s}}},")
        lines.append(f"    {len(ch['desc'])}, {{{ds_signs}}},")
        lines.append(f"    {{{ds_txts}}}")
        lines.append("  },")
    lines.append("};")

    with open(OUT_H, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {OUT_H} ({len(lines)} lines) and staged {len(os.listdir(ASSET_DIR))} portrait PNGs.")


if __name__ == "__main__":
    main()

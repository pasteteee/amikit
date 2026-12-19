"""Writes skill/breeds_wild.json (birds and wild animals) from wild_roster.py + the ops below: edit here, then run."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wild_roster import ROSTER

W = "white"; B = "black"
OPS = {
 # owls (from the duck/chick body): plumage + bill + eye colour
 "snowy_owl": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":"charcoal"},
               {"op":"shape","target":"muzzle","size":0.6},{"op":"marking","kind":"spots","colour":"charcoal","count":9,"on":"body"},
               {"op":"eyes","colour":"yellow"}],
 "barn_owl": [{"op":"colour","target":"all","colour":"golden"},{"op":"marking","kind":"mask","colour":W,"amount":0.9},
              {"op":"marking","kind":"belly","colour":W},{"op":"colour","target":"muzzle","colour":"cream"},{"op":"shape","target":"muzzle","size":0.6}],
 "eagle_owl": [{"op":"colour","target":"all","colour":"tan"},{"op":"marking","kind":"belly","colour":"fawn"},
               {"op":"marking","kind":"stripes","colour":"chocolate","on":"body","every":4},{"op":"colour","target":"muzzle","colour":"charcoal"},
               {"op":"shape","target":"muzzle","size":0.6},{"op":"eyes","colour":"orange"}],
 "little_owl": [{"op":"colour","target":"all","colour":"brown"},{"op":"marking","kind":"spots","colour":W,"count":12},
                {"op":"marking","kind":"eyebrows","colour":W},{"op":"colour","target":"muzzle","colour":"#c9b98a"},
                {"op":"shape","target":"muzzle","size":0.6},{"op":"eyes","colour":"yellow"}],
 # parrots
 "budgie": [{"op":"colour","target":"all","colour":"#7cc242"},{"op":"colour","target":"head","colour":"yellow"},
            {"op":"marking","kind":"stripes","colour":"charcoal","on":"head"},{"op":"colour","target":"muzzle","colour":"#e8c49a"},
            {"op":"shape","target":"muzzle","size":0.7}],
 "cockatiel": [{"op":"colour","target":"all","colour":"grey"},{"op":"colour","target":"head","colour":"yellow"},
               {"op":"spot","colour":"orange","on":"head","where":"cheek_L","size":"medium","mirror":True},
               {"op":"colour","target":"muzzle","colour":"grey"},{"op":"shape","target":"muzzle","size":0.6}],
 "scarlet_macaw": [{"op":"colour","target":"all","colour":"red"},{"op":"marking","kind":"mask","colour":W,"amount":0.6},
                   {"op":"colour","target":"front_legs","colour":"#2f6fc0"},{"op":"colour","target":"tail","colour":"#2f6fc0"},
                   {"op":"colour","target":"muzzle","colour":"cream"},{"op":"shape","target":"muzzle","size":0.8}],
 "blue_gold_macaw": [{"op":"colour","target":"all","colour":"#2f8fd8"},{"op":"marking","kind":"belly","colour":"yellow","amount":0.8},
                     {"op":"marking","kind":"mask","colour":W,"amount":0.6},{"op":"colour","target":"muzzle","colour":B},
                     {"op":"shape","target":"muzzle","size":0.8}],
 "african_grey": [{"op":"colour","target":"all","colour":"silver"},{"op":"marking","kind":"mask","colour":W,"amount":0.5},
                  {"op":"colour","target":"tail","colour":"red"},{"op":"colour","target":"muzzle","colour":B},{"op":"shape","target":"muzzle","size":0.7}],
 "cockatoo": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":"charcoal"},{"op":"shape","target":"muzzle","size":0.7}],
 "lovebird": [{"op":"colour","target":"all","colour":"#5fb648"},{"op":"colour","target":"head","colour":"#f08a3c"},
              {"op":"colour","target":"muzzle","colour":"red"},{"op":"shape","target":"muzzle","size":0.7}],
 # penguins
 "emperor_penguin": [{"op":"colour","target":"all","colour":"#3a4150"},{"op":"colour","target":"head","colour":B},{"op":"marking","kind":"chest","colour":W,"amount":1.0},{"op":"marking","kind":"belly","colour":W,"amount":1.0},{"op":"spot","near":"eyes","place":"outer","colour":"#f2b13c","size":"medium"},{"op":"colour","target":"muzzle","colour":B}],
 "emperor_chick": [{"op":"colour","target":"all","colour":"silver"},{"op":"marking","kind":"mask","colour":W,"amount":0.9},
                   {"op":"colour","target":"head","colour":B},{"op":"marking","kind":"mask","colour":W,"amount":0.9},{"op":"colour","target":"muzzle","colour":B}],
 "adelie_penguin": [{"op":"colour","target":"all","colour":B},{"op":"marking","kind":"chest","colour":W,"amount":1.0},{"op":"marking","kind":"belly","colour":W,"amount":1.0},{"op":"colour","target":"muzzle","colour":"charcoal"},{"op":"marking","kind":"eyebrows","colour":W}],
 "rockhopper_penguin": [{"op":"colour","target":"all","colour":"charcoal"},{"op":"marking","kind":"chest","colour":W,"amount":1.0},{"op":"marking","kind":"belly","colour":W,"amount":1.0},{"op":"marking","kind":"eyebrows","colour":"yellow"},{"op":"colour","target":"muzzle","colour":"#d0542b"},{"op":"eyes","colour":"red"}],
 "little_blue_penguin": [{"op":"colour","target":"all","colour":"#5b7fa6"},{"op":"spot","on":"head","where":"chin","colour":W,"size_mm":[55,30],"wobble":0},{"op":"marking","kind":"chest","colour":W,"amount":1.0},{"op":"marking","kind":"belly","colour":W,"amount":1.0},{"op":"colour","target":"muzzle","colour":"charcoal"}],
 "pekin_duck": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":"orange"}],
 "mandarin_duck": [{"op":"colour","target":"all","colour":"#b0672e"},{"op":"colour","target":"head","colour":"#3a5f8a"},
                   {"op":"marking","kind":"half_face","colour":W},{"op":"colour","target":"muzzle","colour":"red"}],
 "white_goose": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":"orange"},{"op":"shape","target":"muzzle","length":1.3}],
 "swan": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":"#e8692e"},{"op":"spot","on":"muzzle","where":"base","colour":B,"size":"small"}],
 # chickens
 "rhode_island_red": [{"op":"colour","target":"all","colour":"rust"},{"op":"colour","target":"tail","colour":B},{"op":"colour","target":"muzzle","colour":"golden"},{"op":"shape","target":"muzzle","size":0.6}],
 "white_leghorn": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":"golden"},{"op":"shape","target":"muzzle","size":0.6}],
 "silkie": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":"charcoal"},{"op":"shape","target":"muzzle","size":0.5}],
 "rooster": [{"op":"colour","target":"all","colour":"#c8501f"},{"op":"colour","target":"tail","colour":"#1f4f3a"},{"op":"colour","target":"head","colour":"orange"},{"op":"spot","on":"head","where":"top","colour":"red","size_mm":[16,12]},{"op":"spot","on":"head","where":"chin","colour":"red","size":"small"},{"op":"colour","target":"muzzle","colour":"golden"},{"op":"shape","target":"muzzle","size":0.6}],
 # other birds
 "flamingo": [{"op":"colour","target":"all","colour":"pink"},{"op":"colour","target":"muzzle","colour":B}],
 "toucan": [{"op":"colour","target":"all","colour":B},{"op":"marking","kind":"chest","colour":W},{"op":"colour","target":"muzzle","colour":"orange"},{"op":"shape","target":"muzzle","length":1.8,"size":1.2}],
 "robin": [{"op":"colour","target":"all","colour":"#8a6a4a"},{"op":"spot","on":"head","where":"chin","colour":"#e2672e","size_mm":[55,30],"wobble":0},{"op":"marking","kind":"chest","colour":"#e2672e","amount":0.9},{"op":"colour","target":"muzzle","colour":"charcoal"},{"op":"shape","target":"muzzle","size":0.6}],
 "cardinal": [{"op":"colour","target":"all","colour":"red"},{"op":"marking","kind":"mask","colour":B,"amount":0.3},{"op":"colour","target":"muzzle","colour":"orange"},{"op":"shape","target":"muzzle","size":0.7}],
 "bluebird": [{"op":"colour","target":"all","colour":"#3b6fb6"},{"op":"marking","kind":"chest","colour":"#d0743a"},{"op":"marking","kind":"belly","colour":W,"amount":0.4},{"op":"colour","target":"muzzle","colour":"charcoal"},{"op":"shape","target":"muzzle","size":0.6}],
 "sparrow": [{"op":"colour","target":"all","colour":"tan"},{"op":"colour","target":"head","colour":"grey"},{"op":"marking","kind":"belly","colour":"cream"},{"op":"marking","kind":"stripes","colour":"brown","on":"body","every":4},{"op":"colour","target":"muzzle","colour":"charcoal"},{"op":"shape","target":"muzzle","size":0.6}],
 "bullfinch": [{"op":"colour","target":"all","colour":"grey"},{"op":"spot","on":"head","where":"chin","colour":"#e05a4a","size_mm":[55,30],"wobble":0},{"op":"marking","kind":"chest","colour":"#e05a4a","amount":0.9},{"op":"spot","on":"head","where":"top","colour":B,"size_mm":[60,40]},{"op":"colour","target":"front_legs","colour":B},{"op":"colour","target":"tail","colour":B},{"op":"colour","target":"muzzle","colour":B},{"op":"shape","target":"muzzle","size":0.6}],
 "puffin": [{"op":"colour","target":"all","colour":B},{"op":"spot","near":"eyes","place":"around","colour":W,"size_mm":[26,24],"wobble":0},{"op":"marking","kind":"chest","colour":W,"amount":1.0},{"op":"marking","kind":"belly","colour":W,"amount":1.0},{"op":"colour","target":"muzzle","colour":"orange"}],
 "bald_eagle": [{"op":"colour","target":"all","colour":"chocolate"},{"op":"colour","target":"head","colour":W},{"op":"colour","target":"tail","colour":W},{"op":"colour","target":"muzzle","colour":"yellow"},{"op":"shape","target":"muzzle","size":0.8},{"op":"eyes","colour":"yellow"}],
 "crow": [{"op":"colour","target":"all","colour":B},{"op":"colour","target":"muzzle","colour":"charcoal"},{"op":"shape","target":"muzzle","size":0.7}],
 # bears
 "brown_bear": [{"op":"colour","target":"all","colour":"brown"},{"op":"colour","target":"muzzle","colour":"tan"},{"op":"ears","kind":"round","inner":"tan"}],
 "polar_bear": [{"op":"colour","target":"all","colour":W},{"op":"colour","target":"muzzle","colour":W},{"op":"nose","colour":B},{"op":"ears","kind":"round","size":0.8}],
 "black_bear": [{"op":"colour","target":"all","colour":B},{"op":"colour","target":"muzzle","colour":"tan"},{"op":"ears","kind":"round","size":1.1}],
 "giant_panda": [],
 "red_panda": [{"op":"colour","target":"all","colour":"rust"},{"op":"spot","near":"nose","place":"under","colour":W,"size":"large"},{"op":"spot","near":"eyes","place":"over","colour":W,"size":"small"},
               {"op":"colour","target":"legs","colour":"chocolate"},{"op":"marking","kind":"belly","colour":"chocolate"},{"op":"ears","kind":"pointed","size":0.9,"inner":W},
               {"op":"tail","kind":"long"},{"op":"marking","kind":"stripes","colour":"brown","on":"tail"}],
 "koala": [],
 # foxes, wolves
 "red_fox": [{"op":"colour","target":"all","colour":"#e2722e"},{"op":"marking","kind":"chest","colour":W},{"op":"spot","near":"nose","place":"under","colour":W,"size":"large"},{"op":"marking","kind":"socks","colour":"charcoal"},{"op":"marking","kind":"tail_tip","colour":W},{"op":"ears","kind":"pointed","inner":"charcoal"},{"op":"muzzle","length":"long"}],
 "arctic_fox": [{"op":"colour","target":"all","colour":W},{"op":"ears","kind":"pointed","size":0.75,"inner":"cream"},{"op":"nose","colour":B},{"op":"tail","kind":"long"}],
 "fennec_fox": [{"op":"colour","target":"all","colour":"sand"},{"op":"spot","near":"nose","place":"under","colour":"cream","size":"large"},{"op":"ears","kind":"pointed","size":1.7,"inner":"cream"},{"op":"marking","kind":"tail_tip","colour":"charcoal"}],
 "grey_wolf": [{"op":"colour","target":"all","colour":"grey"},{"op":"spot","on":"head","where":"chin","colour":W,"size_mm":[55,30],"wobble":0},{"op":"marking","kind":"chest","colour":W},{"op":"marking","kind":"saddle","colour":"charcoal"},{"op":"ears","kind":"pointed","inner":"cream"},{"op":"tail","kind":"long"},{"op":"eyes","colour":"amber"},{"op":"nose","colour":B},{"op":"muzzle","length":"long"}],
 "arctic_wolf": [{"op":"colour","target":"all","colour":W},{"op":"muzzle","length":"long"},{"op":"spot","near":"nose","place":"under","colour":W,"size":"large"},{"op":"ears","kind":"pointed","inner":"cream"},{"op":"tail","kind":"long"},{"op":"nose","colour":B}],
 # big cats
 "lion": [{"op":"colour","target":"all","colour":"golden"},{"op":"spot","near":"nose","place":"under","colour":"cream","size":"large"},{"op":"ears","kind":"round","size":0.55,"inner":"cream"},{"op":"marking","kind":"tail_tip","colour":"brown"},{"op":"nose","colour":"#8a4a3a"}],
 "tiger": [{"op":"colour","target":"all","colour":"orange"},{"op":"marking","kind":"stripes","colour":B},{"op":"spot","near":"nose","place":"under","colour":W,"size":"large"},{"op":"marking","kind":"chest","colour":W},{"op":"ears","kind":"round","size":0.5,"inner":W},{"op":"nose","colour":"pink"}],
 "white_tiger": [{"op":"colour","target":"all","colour":W},{"op":"marking","kind":"stripes","colour":"charcoal"},{"op":"ears","kind":"round","size":0.5,"inner":"pink"},{"op":"eyes","colour":"eye_blue"},{"op":"nose","colour":"pink"}],
 "snow_leopard": [{"op":"colour","target":"all","colour":"silver"},{"op":"marking","kind":"spots","colour":"charcoal","count":14},{"op":"marking","kind":"belly","colour":W},{"op":"ears","kind":"round","size":0.8},{"op":"tail","kind":"long","length":1.3}],
 "leopard": [{"op":"colour","target":"all","colour":"golden"},{"op":"marking","kind":"spots","colour":"chocolate","count":16},{"op":"spot","near":"nose","place":"under","colour":"cream","size":"large"},{"op":"ears","kind":"round","size":0.85}],
 "cheetah": [{"op":"colour","target":"all","colour":"sand"},{"op":"marking","kind":"spots","colour":B,"count":20},{"op":"spot","near":"nose","place":"under","colour":W,"size":"large"},{"op":"ears","kind":"round","size":0.8},{"op":"tail","kind":"long"}],
 "black_panther": [{"op":"colour","target":"all","colour":B},{"op":"ears","kind":"round","size":0.85},{"op":"eyes","colour":"yellow"},{"op":"tail","kind":"long"}],
 "lynx": [{"op":"colour","target":"all","colour":"fawn"},{"op":"marking","kind":"spots","colour":"brown","count":10},{"op":"spot","near":"nose","place":"under","colour":W,"size":"large"},{"op":"ears","kind":"pointed","inner":W},{"op":"marking","kind":"ear_tips","colour":B},{"op":"tail","kind":"stub"}],
 # others
 "raccoon": [{"op":"colour","target":"all","colour":"grey"},{"op":"marking","kind":"mask","colour":"charcoal","amount":0.6},{"op":"spot","near":"nose","place":"under","colour":W,"size":"large"},{"op":"marking","kind":"stripes","colour":"charcoal","on":"tail"},{"op":"ears","kind":"round","inner":W},{"op":"tail","kind":"long"}],
 "otter": [{"op":"colour","target":"all","colour":"brown"},{"op":"spot","near":"nose","place":"under","colour":"sand","size":"large"},{"op":"marking","kind":"chest","colour":"sand"},{"op":"ears","kind":"round","size":0.6},{"op":"tail","kind":"long"}],
 "hedgehog": [{"op":"colour","target":"all","colour":"chocolate"},{"op":"spot","on":"head","where":"chin","colour":"sand","size_mm":[55,30],"wobble":0},{"op":"marking","kind":"belly","colour":"sand"},{"op":"ears","kind":"round","size":0.6,"inner":"sand"},{"op":"nose","colour":B}],
 "red_squirrel": [{"op":"colour","target":"all","colour":"rust"},{"op":"marking","kind":"chest","colour":"cream"},{"op":"ears","kind":"pointed","size":1.1},{"op":"tail","kind":"up","length":1.6}],
 "deer": [{"op":"colour","target":"all","colour":"caramel"},{"op":"marking","kind":"spots","colour":W,"count":10,"on":"body"},{"op":"spot","on":"head","where":"chin","colour":"cream","size_mm":[55,30],"wobble":0},{"op":"ears","kind":"pointed","size":1.3,"inner":"cream"},{"op":"tail","kind":"stub"},{"op":"nose","colour":B}],
 "elephant": [{"op":"colour","target":"all","colour":"#9ea3ad"},{"op":"ears","kind":"side","size":2.4,"inner":"pink"},{"op":"muzzle","length":"very_long"}],
 "monkey": [{"op":"colour","target":"all","colour":"brown"},{"op":"marking","kind":"half_face","colour":"sand"},{"op":"ears","kind":"round","inner":"sand"},{"op":"tail","kind":"long","length":1.4}],
 "sloth": [{"op":"colour","target":"all","colour":"#a08a70"},{"op":"spot","on":"head","where":"chin","colour":"cream","size_mm":[55,30],"wobble":0},{"op":"marking","kind":"eye_patch","colour":"chocolate","amount":0.2}],
 "capybara": [],
 "giraffe": [{"op":"colour","target":"all","colour":"#e7b45a"},{"op":"marking","kind":"spots","colour":"#9a5a2a","count":24},{"op":"ears","kind":"pointed","size":0.9,"inner":"cream"},{"op":"nose","colour":"brown"}],
 "mallard": [{"op": "colour", "target": "all", "colour": "#9a7b5a"}, {"op": "colour", "target": "head", "colour": "#1f6b45"}, {"op": "marking", "kind": "collar", "colour": "white"}, {"op": "colour", "target": "muzzle", "colour": "yellow"}],
}

EXTRA_ALIASES = {"eagle_owl": ["филин", "eagle-owl"], "budgie": ["budgerigar", "волнистый попугайчик", "волнистик"],
 "white_goose": ["goose", "гусь", "гусёнок"], "polar_bear": ["белый медведь", "умка"], "giant_panda": ["panda bear"],
 "rooster": ["петух", "петушок", "cockerel"], "silkie": ["шёлковая курица", "silkie"], "black_panther": ["пантера"],
 "red_squirrel": ["белка", "белочка", "squirrel"], "deer": ["оленёнок", "fawn", "бэмби"], "monkey": ["обезьянка"]}

out = {}
for rid, model, species, en, ru, group in ROSTER:
    al = [en.lower(), ru.lower(), model] + EXTRA_ALIASES.get(rid, [])
    out[rid] = {"species": species, "name": en, "name_ru": ru, "group": group,
                "aliases": list(dict.fromkeys(al)), "ops": OPS[rid]}
dst = Path(__file__).resolve().parent.parent / "breeds_wild.json"
dst.write_text(json.dumps({"about": "Birds and wild animals: species (and subspecies) as customisation ops on the starter of the nearest model (owl -> duck/chick, tiger -> cat, wolf -> dog). Same format as breeds.json; species = the word the site sends (starter.words_species) so the preset applies to the substitute class.", "breeds": out}, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(out), "presets")

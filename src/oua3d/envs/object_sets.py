"""Curated YCB object sets for target-object picking.

Each entry maps a ManiSkill YCB model id (`ycb:<id>`) to the category name used in
instructions ("pick up the {name}"). Names are unique within a set so that an
instruction never refers to two objects in one scene.

OBJECT_SET_V0 selection rules (sizes are scaled bounding boxes from
`mani_skill2_ycb/info_pick_v0.json`; the Panda gripper opens to 8 cm):
  * keep objects whose smaller horizontal extent is <= 7.6 cm, plus the mug
    (graspable by rim or handle; our running example);
  * drop flat/thin items (cutlery, tools, clamps, sponge, wrench), tiny items
    (dice, marbles, small duplo, airplane parts), oversized items (bowl, plate,
    skillet lid, chain, pitcher, drill), and the four objects the stock
    PickSingleYCB task also excludes;
  * keep one variant per category (cups, blocks) so names stay unambiguous.
v1 (below) removes from the targets the objects the scripted expert cannot pick.

OBJECT_SET_V1 keeps all v0 objects in scenes but restricts
which can be the *target*. Distractor-only objects, from 100 single + 100 clutter
expert episodes (seeds 0-99):
  * never had a feasible top-down grasp (narrowest width 7.2-7.6 cm vs 7.9 cm
    opening minus clearance): pudding box, gelatin box, wood block, cracker box,
    apple, baseball, coffee can;
  * mustard bottle: grasp found but only 3/6 clutter successes (heavy bottle
    slips out of a grasp at its narrow cap).
They remain useful as occluders.
"""

from dataclasses import dataclass

OBJECT_SET_V0: dict[str, str] = {
    "002_master_chef_can": "coffee can",
    "003_cracker_box": "cracker box",
    "004_sugar_box": "sugar box",
    "005_tomato_soup_can": "soup can",
    "006_mustard_bottle": "mustard bottle",
    "007_tuna_fish_can": "tuna can",
    "008_pudding_box": "pudding box",
    "009_gelatin_box": "gelatin box",
    "010_potted_meat_can": "meat can",
    "011_banana": "banana",
    "012_strawberry": "strawberry",
    "013_apple": "apple",
    "014_lemon": "lemon",
    "015_peach": "peach",
    "016_pear": "pear",
    "017_orange": "orange",
    "018_plum": "plum",
    "021_bleach_cleanser": "bleach bottle",
    "025_mug": "mug",
    "036_wood_block": "wood block",
    "038_padlock": "padlock",
    "055_baseball": "baseball",
    "056_tennis_ball": "tennis ball",
    "058_golf_ball": "golf ball",
    "061_foam_brick": "foam brick",
    "065-c_cups": "cup",
    "077_rubiks_cube": "rubik's cube",
}

V1_DISTRACTOR_ONLY = frozenset(
    {
        "008_pudding_box",
        "009_gelatin_box",
        "036_wood_block",
        "003_cracker_box",
        "013_apple",
        "055_baseball",
        "002_master_chef_can",
        "006_mustard_bottle",
    }
)


@dataclass(frozen=True)
class ObjectSet:
    names: dict[str, str]  # model id -> category name, for every object that may appear
    target_ids: frozenset[str]  # subset that may be chosen as the target

    def __post_init__(self):
        if not self.target_ids <= set(self.names):
            raise ValueError("target ids must be a subset of the object set")
        if len(set(self.names.values())) != len(self.names):
            raise ValueError("category names must be unique")


OBJECT_SETS: dict[str, ObjectSet] = {
    "v0": ObjectSet(OBJECT_SET_V0, frozenset(OBJECT_SET_V0)),
    "v1": ObjectSet(OBJECT_SET_V0, frozenset(OBJECT_SET_V0) - V1_DISTRACTOR_ONLY),
}


def instruction_for(name: str) -> str:
    """Instruction template (category names only, no free-form language)."""
    return f"pick up the {name}"

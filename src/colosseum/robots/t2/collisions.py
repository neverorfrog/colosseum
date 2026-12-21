"""Booster T2 collision configurations."""


from mjlab.utils.spec_config import CollisionCfg


# Ground contact: the foot box (ankle_collision), condim 3, as Booster's T2 model.
# The sole capsules (foot1-4) at condim 3 learned a two-footed hop.
FEET_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_ankle_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(1.0,),
)

# Limb-vs-limb self-collision: left arm 4, right arm 8, left leg 16, right leg 32,
# torso 64 (trunk box + waist_box_collision; the waist mesh itself is too costly).
# Proxies are capsules and boxes only: a cylinder or mesh pair goes through EPA, ~12 GB of scratch at 4096 envs. The
# ankle box is also the ground contact, so it keeps FEET_COLLISION's terrain bit,
# condim and priority.
LEFT_ARM_GEOMS = r"^left_(upperarm|forearm|wrist_pitch_link|wrist_roll_link)_collision$"
RIGHT_ARM_GEOMS = r"^right_(upperarm|forearm|wrist_pitch_link|wrist_roll_link)_collision$"
LEFT_LEG_GEOMS = r"^left_(hip_pitch_link|thigh|knee|calf)_collision$"
RIGHT_LEG_GEOMS = r"^right_(hip_pitch_link|thigh|knee|calf)_collision$"
LEFT_FOOT_GEOM = r"^left_ankle_collision$"
RIGHT_FOOT_GEOM = r"^right_ankle_collision$"
TORSO_GEOMS = r"^(trunk|waist_box)_collision$"
LEFT_ARM_BIT, RIGHT_ARM_BIT, LEFT_LEG_BIT, RIGHT_LEG_BIT, TORSO_BIT = 4, 8, 16, 32, 64
ARM_BITS = LEFT_ARM_BIT | RIGHT_ARM_BIT
# Each arm accepts the other arm; legs accept both arms and the other leg; torso accepts both arms.
LEFT_ARM_CONTYPE, LEFT_ARM_CONAFF = LEFT_ARM_BIT, RIGHT_ARM_BIT
RIGHT_ARM_CONTYPE, RIGHT_ARM_CONAFF = RIGHT_ARM_BIT, LEFT_ARM_BIT
LEFT_CONTYPE, LEFT_CONAFF = LEFT_LEG_BIT, ARM_BITS | RIGHT_LEG_BIT
RIGHT_CONTYPE, RIGHT_CONAFF = RIGHT_LEG_BIT, ARM_BITS | LEFT_LEG_BIT
TORSO_CONTYPE, TORSO_CONAFF = TORSO_BIT, ARM_BITS  # the torso accepts the arms only

LIMB_SELF_COLLISION = CollisionCfg(
  geom_names_expr=(
    LEFT_ARM_GEOMS,
    RIGHT_ARM_GEOMS,
    LEFT_LEG_GEOMS,
    RIGHT_LEG_GEOMS,
    LEFT_FOOT_GEOM,
    RIGHT_FOOT_GEOM,
    TORSO_GEOMS,
  ),
  contype={
    LEFT_ARM_GEOMS: LEFT_ARM_CONTYPE,
    RIGHT_ARM_GEOMS: RIGHT_ARM_CONTYPE,
    LEFT_LEG_GEOMS: LEFT_CONTYPE,
    RIGHT_LEG_GEOMS: RIGHT_CONTYPE,
    LEFT_FOOT_GEOM: LEFT_CONTYPE,
    RIGHT_FOOT_GEOM: RIGHT_CONTYPE,
    TORSO_GEOMS: TORSO_CONTYPE,
  },
  conaffinity={
    LEFT_ARM_GEOMS: LEFT_ARM_CONAFF,
    RIGHT_ARM_GEOMS: RIGHT_ARM_CONAFF,
    LEFT_LEG_GEOMS: LEFT_CONAFF,
    RIGHT_LEG_GEOMS: RIGHT_CONAFF,
    LEFT_FOOT_GEOM: LEFT_CONAFF | 1,
    RIGHT_FOOT_GEOM: RIGHT_CONAFF | 1,
    TORSO_GEOMS: TORSO_CONAFF,
  },
  condim={LEFT_FOOT_GEOM: 3, RIGHT_FOOT_GEOM: 3, r".*": 1},
  priority={LEFT_FOOT_GEOM: 1, RIGHT_FOOT_GEOM: 1, r".*": 0},
  disable_other_geoms=False,
)


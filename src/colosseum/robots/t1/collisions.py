"""Booster T1 collision configurations."""

from mjlab.utils.spec_config import CollisionCfg

# Ground contact: one flat box per foot (booster_gym), condim 3.
FEET_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot_box_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(1.0,),
)

# Limb-vs-limb self-collision on the primitive proxies in t1.xml (not the meshes).
# Two geoms collide if either one's conaffinity has a bit of the other's contype.
# Bits 1 and 2 are terrain and ball (ball_spec.py), so limb bits start at 4.
ARM_GEOMS = r"^(left|right)_(shoulder|upper_arm|elbow|lower_arm)_collision$"
LEFT_LEG_GEOMS = r"^left_(thigh|knee|shin|foot_hull)_collision$"
RIGHT_LEG_GEOMS = r"^right_(thigh|knee|shin|foot_hull)_collision$"
ARM_BIT, LEFT_LEG_BIT, RIGHT_LEG_BIT = 4, 16, 32
# A leg accepts the arms and the other leg; arms accept nothing (the legs accept them).
ARM_CONTYPE, ARM_CONAFF = ARM_BIT, 0
LEFT_CONTYPE, LEFT_CONAFF = LEFT_LEG_BIT, ARM_BIT | RIGHT_LEG_BIT
RIGHT_CONTYPE, RIGHT_CONAFF = RIGHT_LEG_BIT, ARM_BIT | LEFT_LEG_BIT

LIMB_SELF_COLLISION = CollisionCfg(
  geom_names_expr=(ARM_GEOMS, LEFT_LEG_GEOMS, RIGHT_LEG_GEOMS),
  contype={
    ARM_GEOMS: ARM_CONTYPE,
    LEFT_LEG_GEOMS: LEFT_CONTYPE,
    RIGHT_LEG_GEOMS: RIGHT_CONTYPE,
  },
  conaffinity={
    ARM_GEOMS: ARM_CONAFF,
    LEFT_LEG_GEOMS: LEFT_CONAFF,
    RIGHT_LEG_GEOMS: RIGHT_CONAFF,
  },
  condim=1,
  priority=0,
  disable_other_geoms=False,
)

# Arm-vs-torso, on top of LIMB_SELF_COLLISION: torso boxes on bit 64, which the
# upper arm, elbow and lower arm accept. The shoulder spheres stay off the torso.
TORSO_GEOMS = r"^torso_(lower|upper)_collision$"
ARM_NO_SHOULDER_GEOMS = r"^(left|right)_(upper_arm|elbow|lower_arm)_collision$"
TORSO_BIT = 64

ARM_TORSO_COLLISION = CollisionCfg(
  geom_names_expr=(TORSO_GEOMS, ARM_NO_SHOULDER_GEOMS),
  contype={TORSO_GEOMS: TORSO_BIT, ARM_NO_SHOULDER_GEOMS: ARM_CONTYPE},
  conaffinity={TORSO_GEOMS: 0, ARM_NO_SHOULDER_GEOMS: ARM_CONAFF | TORSO_BIT},
  condim=1,
  priority=0,
  disable_other_geoms=False,
)

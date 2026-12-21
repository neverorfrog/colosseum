from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)

from .constants import BASE_BODY_NAME, FOOT_GEOM_NAMES

##
# Contact sensors
##

# Each foot vs the terrain, with air time.
FEET_GROUND_CONTACT_SENSOR = ContactSensorCfg(
  name="feet_ground_contact",
  primary=ContactMatch(
    mode="subtree",
    pattern=r"^(left_foot_link|right_foot_link)$",
    entity="robot",
  ),
  secondary=ContactMatch(mode="body", pattern="terrain"),
  fields=("found", "force"),
  reduce="netforce",
  num_slots=1,
  track_air_time=True,
)

# Any non-foot geom vs the terrain.
NONFOOT_GROUND_CONTACT_SENSOR = ContactSensorCfg(
  name="nonfoot_ground_touch",
  primary=ContactMatch(
    mode="geom",
    entity="robot",
    pattern=r".+",
    exclude=tuple(FOOT_GEOM_NAMES),
  ),
  secondary=ContactMatch(mode="body", pattern="terrain"),
  fields=("found", "force"),
  reduce="none",
  num_slots=1,
  history_length=4,
)

# Robot vs itself. The exclude does not drop the feet: in subtree mode it filters
# the matched roots (only "Trunk"), so foot-vs-foot counts here too; see
# NONFOOT_SELF_COLLISION_SENSOR.
SELF_COLLISION_SENSOR = ContactSensorCfg(
  name="self_collision",
  primary=ContactMatch(
    mode="subtree",
    pattern="Trunk",
    entity="robot",
    exclude=("left_foot_link", "right_foot_link"),
  ),
  secondary=ContactMatch(
    mode="subtree",
    pattern="Trunk",
    entity="robot",
    exclude=("left_foot_link", "right_foot_link"),
  ),
  fields=("found", "force"),
  reduce="none",
  num_slots=1,
  history_length=4,
)

# Limb self-collision without foot-vs-foot: the arm, torso and leg proxies, any
# partner (arm vs torso, arm vs leg, leg vs leg, a foot clipping the other leg).
NONFOOT_SELF_COLLISION_SENSOR = ContactSensorCfg(
  name="nonfoot_self_collision",
  primary=ContactMatch(
    mode="geom",
    entity="robot",
    pattern=(
      r"^(left|right)_(shoulder|upper_arm|elbow|lower_arm|thigh|knee|shin)_collision$",
      r"^torso_(lower|upper)_collision$",
    ),
  ),
  fields=("found", "force"),
  reduce="none",
  num_slots=1,
  history_length=4,
)

# Foot vs foot, through the foot_hull boxes (the only foot geoms on the limb bits).
FOOT_FOOT_CONTACT_SENSOR = ContactSensorCfg(
  name="foot_foot_contact",
  primary=ContactMatch(
    mode="subtree",
    pattern="left_foot_link",
    entity="robot",
  ),
  secondary=ContactMatch(
    mode="subtree",
    pattern="right_foot_link",
    entity="robot",
  ),
  fields=("found", "force"),
  reduce="netforce",
  num_slots=1,
  history_length=4,
)

# Foot vs the opposite leg (same-side pairs can't collide under LIMB_SELF_COLLISION).
FOOT_LEG_CONTACT_SENSOR = ContactSensorCfg(
  name="foot_leg_contact",
  primary=ContactMatch(
    mode="subtree",
    pattern=r"^(left|right)_foot_link$",
    entity="robot",
  ),
  secondary=ContactMatch(
    mode="geom",
    entity="robot",
    pattern=r"^(left|right)_(thigh|knee|shin)_collision$",
  ),
  fields=("found", "force"),
  reduce="netforce",
  num_slots=1,
  history_length=4,
)


##
# Height scans
##

FOOT_HEIGHT_SCAN = TerrainHeightSensorCfg(
  name="foot_height_scan",
  frame=tuple(
    ObjRef(type="site", name=s, entity="robot") for s in ("left_foot", "right_foot")
  ),
  pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=6),
  ray_alignment="yaw",
  max_distance=1.0,
  exclude_parent_body=True,
  include_geom_groups=(0,),  # Terrain only.
)

# Base clearance above the terrain under the robot; privileged critic obs only.
BASE_HEIGHT_SCAN = TerrainHeightSensorCfg(
  name="base_height_scan",
  frame=(ObjRef(type="body", name=BASE_BODY_NAME, entity="robot"),),
  pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=4),
  ray_alignment="yaw",
  reduction="min",  # -> [B, 1] scalar clearance
  max_distance=1.0,
  exclude_parent_body=True,
  include_geom_groups=(0,),  # Terrain only.
)

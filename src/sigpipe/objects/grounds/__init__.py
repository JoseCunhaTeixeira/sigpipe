"""Grounds: elastic and soil columns, and grounds along a line.

- velocity_model.py: an elastic material (Elastic), a column of its layers (VelocityModel),
  columns along a line (VelocitySection), a section on a grid (VelocityGrid).
- petro_model.py: soils (SoilType, SoilProperties, AnySoil), a soil column (PetroModel), soil
  columns along a line (PetroSection) and on a grid (PetroGrid).
- rock_physics.py: a soil column's rock physics, its constants (RockPhysics) and its profile
  with depth (RockPhysicsProfile).
- ground.py: a ground along a line as the forward models read it (Ground, LineGround).
- sections.py: a line's ground as a section: the windows' columns (SectionWindow) smoothed along
  it (AlongLine), its shear velocities on a grid (LineSection), a rock-physics quantity on a grid
  (RockPhysicsGrid, RockPhysicsQuantity).
"""

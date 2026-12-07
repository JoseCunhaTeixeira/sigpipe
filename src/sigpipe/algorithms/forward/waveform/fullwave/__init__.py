"""The full-wave model: a ground's records from a full-wave modeler, SPECFEM2D (v8.1.0) today.

- shots.py: a line's shots, made together (synthesize_shots), each from its parts' runs
  (shot_parts, part_mesh, point_source).
- mesh.py: a shot's ground meshed, axisymmetric (side_mesh) or in plane strain (section_mesh): a
  Mesh, and its GLL points (gll_points).
- runs.py: SPECFEM2D's runs: a run's files (prepare: a Run), run or read where kept (simulate,
  in cache_folder).
- programs.py: SPECFEM2D's programs found (find_programs: Programs, else ProgramsMissing) and
  told (check, describe).
- installing.py: SPECFEM2D built (install), here or in a Docker image, by build.sh and the
  Dockerfile beside it; `python -m sigpipe.specfem2d install` runs it."""

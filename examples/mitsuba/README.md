# Mitsuba XML export examples

These are synthetic examples of the **actual XML output** of
[`make_mitsuba_scene_xml()`](../../src/python/ssb_python/online_5g_python_cfo_json_scp.py)
with the default geometry/material parameters, the repository's
[position map](../../config/sionna_mitsuba_position_map.json), and a frequency
of 3.54144 GHz. The timestamps, confidence values, and inference states are
illustrative, not measured data. No USRP is needed to generate these examples.

- [person_P5.xml](person_P5.xml): valid detection at P5, confidence 0.95.
  The intended base position is (2, 6, 0) m, with yaw 0 degrees.
- [empty.xml](empty.xml): valid empty detection, confidence 0.98. As in the
  online pipeline, the exported position label is `none` and no person
  geometry is included.

## Format

The export is plain-text XML using the Mitsuba 3 scene schema
(`<scene version="3.0.0">`). It contains inference metadata in comments,
a diffuse visual BSDF placeholder, and, for occupied states, two shapes
representing the body and head. Their dimensions and positions are expressed
in meters. The electromagnetic parameters are encoded in a comment:
relative permittivity 38, relative permeability 1, conductivity 1.46 S/m,
and frequency 3.54144 GHz. They are the exporter's defaults, not separately
validated human-tissue parameters.

The export is a dynamic person-state scene, **not** a complete laboratory
model, RF simulation, or CSI dataset. There are no walls, antennas, cameras,
external mesh files, or ray-tracing results.

## Compatibility

These files deliberately preserve the exporter output without correcting its
geometry or materials. They are well-formed XML, but are not verified
loadable scenes. In particular:

- Mitsuba 3's [sphere plugin](https://mitsuba.readthedocs.io/en/v3.6.1/src/generated/plugins_shapes.html#sphere-sphere)
  does not support non-uniform scaling, which the current body representation uses.
- Recent [Sionna RT scene loaders](https://nvlabs.github.io/sionna/_modules/sionna/rt/scene.html)
  require triangle meshes and radio materials, so a consumer must convert
  the proxy geometry to a triangulated mesh (e.g. PLY or OBJ), apply the
  intended pose, and map the material to a Sionna RadioMaterial. XML comments
  do not configure electromagnetic properties automatically.

The files document the current interface; they are not a replacement for
the downstream scene conversion.

## Online export

The existing command in the [main README](../../README.md#5-quick-start-5g-online-sensing)
enables this output using `--enable-mitsuba-export` and
`--mitsuba-position-map-json config/sionna_mitsuba_position_map.json`.
The default live filename is `results/online/live_person_sionna_scene.xml`.

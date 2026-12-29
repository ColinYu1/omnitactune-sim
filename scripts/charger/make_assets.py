"""Writes the charger and the power strip into HydroShear's asset folder. Run once.

The strip has three outlets; the middle one is the target. Prongs and slots are exact boxes.
Frames: charger origin = tip of the prongs, z up. Strip origin = where that tip is when the charger is fully in."""
import importlib.util
import os

import _path  # noqa: F401
import trimesh

from omnitactune.charger.geometry import (BODY, OUTLET_PITCH, PRONG_GAP, PRONG_LENGTH, PRONG_THICKNESS, PRONG_WIDTH, SLOT_DEPTH, SLOT_THICKNESS,
                              SLOT_WIDTH, STRIP)

WHITE, METAL, GREY, DARK = '.93 .93 .95 1', '.55 .55 .5 1', '.35 .42 .5 1', '.03 .03 .03 1'
assets = os.path.join(os.path.dirname(os.path.dirname(importlib.util.find_spec('rl').origin)), 'assets')
os.makedirs(f'{assets}/industreal/mesh/charger', exist_ok=True)


def box(lo, hi, color):
    size, centre = [b - a for a, b in zip(lo, hi)], [(a + b) / 2 for a, b in zip(lo, hi)]
    shape = '<origin xyz="{:.6f} {:.6f} {:.6f}"/><geometry><box size="{:.6f} {:.6f} {:.6f}"/></geometry>'.format(*centre, *size)
    name = color.replace(' ', '_')
    return f'<visual>{shape}<material name="{name}"><color rgba="{color}"/></material></visual><collision>{shape}</collision>\n'


def write_urdf(name, content):
    with open(f'{assets}/industreal/urdf/{name}.urdf', 'w') as f:
        f.write(f'<?xml version="1.0"?>\n<robot name="{name}"><link name="{name}">\n{content}</link></robot>\n')


body = trimesh.creation.box(BODY)
body.apply_translation((0, 0, PRONG_LENGTH + BODY[2] / 2))
for _ in range(3):
    body = body.subdivide()
body.export(f'{assets}/industreal/mesh/charger/charger_body.obj')
mesh = '<geometry><mesh filename="../mesh/charger/charger_body.obj"/></geometry>'
plug = f'<visual>{mesh}<material name="white"><color rgba="{WHITE}"/></material></visual>\n'
plug += '<collision><geometry><mesh filename="../mesh/charger/charger_body.obj"/></geometry><sdf resolution="128"/></collision>\n'
for y in (-PRONG_GAP / 2, PRONG_GAP / 2):
    plug += box((-PRONG_WIDTH / 2, y - PRONG_THICKNESS / 2, 0), (PRONG_WIDTH / 2, y + PRONG_THICKNESS / 2, PRONG_LENGTH + .002), METAL)
write_urdf('charger_plug', plug)

X, Y, top = STRIP[0] / 2, STRIP[1] / 2, PRONG_LENGTH
floor, half = top - SLOT_DEPTH, SLOT_THICKNESS / 2
strip, y = box((-X, -Y, top - STRIP[2]), (X, Y, floor), DARK), -Y
for c in sorted(outlet + side for outlet in (-OUTLET_PITCH, 0, OUTLET_PITCH) for side in (-PRONG_GAP / 2, PRONG_GAP / 2)):
    strip += box((-X, y, floor), (X, c - half, top), GREY)                   # wall up to this slot, then its two ends
    strip += box((-X, c - half, floor), (-SLOT_WIDTH / 2, c + half, top), GREY)
    strip += box((SLOT_WIDTH / 2, c - half, floor), (X, c + half, top), GREY)
    y = c + half
strip += box((-X, y, floor), (X, Y, top), GREY)
write_urdf('power_strip', strip)

with open(f'{assets}/tacsl/yaml/charger_asset_info.yaml', 'w') as f:
    f.write(f'''charger_strip:
    charger:
        urdf_par_dir: 'industreal'
        urdf_path: 'charger_plug'
        width: {BODY[0]}
        length: {PRONG_LENGTH + BODY[2]}
        density: 1000.0
        friction: 1.0
    strip:
        urdf_par_dir: 'industreal'
        urdf_path: 'power_strip'
        width: {SLOT_WIDTH}
        depth: {SLOT_WIDTH}
        height: {PRONG_LENGTH}
        density: 1000.0
        friction: 0.5
''')
print('wrote the charger and the power strip to', assets)

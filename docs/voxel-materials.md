# Checking the voxel palette

These checks compare the palette with `143ea01` on the M1 Max. The recipe options
are in [Choose which material wins in a voxel](models.md#choose-which-material-wins-in-a-voxel).

## Coverage and appearance

- Adjacent red and green cards split one voxel in half, then seven to one. Both CPU
  paths and the Metal baker picked the first material on a tie. With priority 20 the
  smaller patch won. Its colour still contributed only one eighth of the blend.
- The headless Bevy `check` example reads the deferred buffers of a glossy, metallic
  and glowing rock. It compares the mesh with Bevy's ordinary mesh and checks the
  same material on compact voxels after a file round trip. It also checks roughness
  and metal on far meshes. These comparisons caught a material word left over from
  an object behind the voxels. The shader now uses Bevy's byte conversion.
- Wooded Ridge at 1920 × 1080, paused at maximum quality, changed by less than
  0.001 per channel on average on a 0 to 255 scale in each of `overlook` and `pines`.
  The separate pine changed by 0.107 and 0.075 at 0.5 and 1.5 model sizes.
- In the moving crowd the mean of each channel changed by less than 0.01. The
  pattern of sampled pixels differs between captures, so this is a check on overall
  brightness. The three stored voxel levels had identical checksums.

## Memory

The voxel columns count the decoded level sections. File sizes include everything.
All four cases used one material per voxel part.

| Model | Entries | Voxel bytes before and after | File bytes before | File bytes after |
| --- | ---: | ---: | ---: | ---: |
| Crowd tree | 1 | 948,780 | 509,318 | 509,424 |
| Ridge pine | 11 | 1,247,044 | 2,388,819 | 2,388,868 |
| Ridge linden | 1 | 4,637,576 | 33,148,644 | 33,148,763 |
| Ridge scenery | 313 | 65,168,980 | 37,082,424 | 37,082,523 |

The camera uploaded 32 bytes per palette entry in these runs, and keeps one default
entry. An entry now takes 48 bytes, because it also holds the material's number. A draw
list uses an extra four bytes per slot for the palette reference. With 4,096 trees
and four passes, allocated list and instance memory, including the palette buffer,
went from 4,456,448 to 4,718,848 bytes. Resident voxel data stayed at 255,828 bytes.
A compact field with one base colour and multiple winning indices now needs a colour
word for each voxel. The compact encoding test covers this case and index 255.

## Timing

The release trials used `grove` with `--count 4096 --pixels 88 --spacing 0.22
--pairs 24 --passes 4` and a three-level TICO5 field starting at 0.1. The machine
was handling a backup and other background work. The runs verify the scene and
draw counts. The 2% budget for the camera pass still needs a quiet comparison.

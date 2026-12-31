//! Read, write and stream combined models without a device.
use glam::{UVec3, Vec3};
use lodlets::voxels::{Density, Grid, Level, Voxels, cluster_grid};
use lodlets::{
    ModelFile, StoredLevel, StoredVoxels,
    file::{
        MAGIC,
        container::{Codec, Table},
    },
    ranges::{MemoryRanges, RangeSource},
};
use std::sync::Arc;

// Baked with the CPU CLI. One double-sided
// triangle (origin, X, Y), both representations, voxel edges 0.125 and 0.25.
const CARD: &[u8] = include_bytes!("fixtures/card.lodlets");

#[test]
fn readers_agree_on_the_signature_and_version_before_checking_the_table() {
    let check = |bytes: &[u8], expected: &str| {
        let whole = ModelFile::from_bytes(bytes).unwrap_err().to_string();
        let source = Arc::new(MemoryRanges(bytes.into()));
        let streamed = pollster::block_on(ModelFile::open(source))
            .unwrap_err()
            .to_string();
        assert_eq!(whole, expected);
        assert_eq!(streamed, whole);
    };
    for length in 0..40 {
        check(
            &CARD[..length],
            &std::io::Error::from(std::io::ErrorKind::UnexpectedEof).to_string(),
        );
    }
    let mut bytes = CARD.to_vec();
    // Even with a stale checksum and an impossible section count, report the version first.
    bytes[28..32].fill(255);
    for (version, update) in [(0u32, ""), (2, " You can also update LODlets.")] {
        bytes[8..12].copy_from_slice(&version.to_le_bytes());
        let error = format!(
            "This file has format version {version}, but this LODlets reads version 1. Bake the model again.{update}"
        );
        check(&bytes, &error);
        check(&bytes[..12], &error);
    }
    bytes[0] = 0;
    for data in [&bytes[..], b"wrong file"] {
        check(data, "Not a .lodlets file (invalid file signature).");
    }
}

#[test]
fn a_combined_bake_round_trips_without_the_gpu_crate() -> anyhow::Result<()> {
    assert_eq!(&CARD[..8], b"LODLETS\0");
    assert_eq!(&CARD[8..12], &1u32.to_le_bytes());
    assert_eq!(lodlets::file::FORMAT_VERSION, 1);
    let model = ModelFile::from_bytes(CARD)?;
    assert_eq!(model.recipe().voxlets.widths(), [0.125, 0.25]);
    assert_eq!(model.recipe().defaults.lod, Some(lodlets::Use::Both.into()));
    assert_eq!(model.lods().len(), 1);
    let lod = &model.lods()[0];
    assert_eq!(lod.hierarchy.meshlets.len(), 1);
    assert_eq!(lod.lengths(), [3, 1]);
    assert_eq!(model.voxels()[0].as_ref().unwrap().levels().len(), 2);
    lodlets::selection::MeshletTables::new(&lod.hierarchy, 0.5)?;

    let path = std::env::temp_dir().join(format!("lodlets-card-{}.lodlets", std::process::id()));
    model.save(&path)?;
    let loaded = ModelFile::read(&path);
    std::fs::remove_file(path)?;
    assert_eq!(loaded?, model);

    let source = MemoryRanges(CARD.into());
    let lazy = pollster::block_on(ModelFile::open(Arc::new(source)))?;
    assert_eq!(lazy.recipe(), model.recipe());
    assert_eq!(lazy.lods(), model.lods());
    assert!(lazy.voxels()[0].as_ref().unwrap().levels()[0].unread() > 0);
    Ok(())
}

#[test]
fn assembling_a_model_checks_the_layout_and_compressed_table() {
    let file = ModelFile::from_bytes(CARD).unwrap();
    let assemble = |layout, lods| {
        ModelFile::new(
            file.fingerprint(),
            layout,
            file.vertices().clone(),
            file.colors().clone(),
            lods,
            file.voxels().to_vec(),
            file.images().to_vec(),
        )
    };
    let layout = file.layout().clone();
    let mut lods = file.lods().to_vec();
    assert_eq!(assemble(layout.clone(), lods.clone()).unwrap(), file);

    let mut wrong = layout.clone();
    wrong.recipe.meshlets.group_size = 0;
    assert!(assemble(wrong, lods.clone()).is_err());
    let mut wrong = layout.clone();
    wrong.lods[0].surface = usize::MAX;
    assert!(assemble(wrong, lods.clone()).is_err());
    let mut empty = lods.clone();
    empty[0].table[0].bytes = 0;
    empty[0].stream.clear();
    assert!(assemble(layout.clone(), empty).is_err());

    lods[0].table[0].first_word = 1;
    assert!(assemble(layout, lods).is_err());
}

const CELL: [u32; 6] = [0x123456, 0xb0003c00, 0x38003000, 0x3400b100, 0x3fa0_0000, 0];

/// Three sizes with different voxels. The coarsest one is empty if `faint` is set.
fn sample(faint: bool) -> Voxels {
    let fine = Grid {
        dims: UVec3::new(36, 20, 28),
        lower: Vec3::splat(-1.),
        edge: 0.125,
    };
    let middle = cluster_grid(fine);
    let coarse = cluster_grid(middle);
    let level = |grid: Grid, ids: &[u32]| {
        Level::pack(grid, Density::Uniform, ids.iter().map(|&i| (i, CELL))).unwrap()
    };
    let n = fine.cells();
    let last: &[u32] = if faint { &[] } else { &[0, 1] };
    let levels = vec![
        level(fine, &[0, 31, 32, 63, 65, n - 17, n - 1]),
        level(middle, &[0, 9, middle.cells() - 1]),
        level(coarse, last),
    ];
    Voxels::new([7; 16], levels).unwrap()
}

fn saved(voxels: &StoredVoxels) -> Vec<u8> {
    ModelFile::from_voxels(voxels.clone())
        .unwrap()
        .to_bytes()
        .unwrap()
}

#[test]
fn standalone_voxels_preserve_their_own_palette() -> anyhow::Result<()> {
    let stored = StoredVoxels::new(&sample(false), true);
    let build = |palette| ModelFile::from_voxels_with_palette(stored.clone(), palette);
    let matte = lodlets::VoxelMaterial::default();
    let plain = ModelFile::from_voxels(stored.clone())?;
    assert_eq!(plain.layout().parts[0].palette, [matte]);
    let leaf = lodlets::VoxelMaterial {
        diffuse_transmission: 0.6,
        transmission_color: Vec3::Y,
        ..matte
    };
    let file = build(vec![leaf, matte])?;
    let copy = ModelFile::from_bytes(&file.to_bytes()?)?;
    assert_eq!(copy.layout().parts[0].palette, [leaf, matte]);
    assert!(build(vec![]).is_err());
    assert!(build(vec![matte; 257]).is_err());
    assert!(
        build(vec![lodlets::VoxelMaterial {
            diffuse_transmission: f32::NAN,
            ..matte
        }])
        .is_err()
    );
    Ok(())
}

#[test]
fn a_voxel_model_knows_whether_it_is_opaque() {
    let grid = Grid {
        dims: UVec3::splat(4),
        lower: Vec3::ZERO,
        edge: 0.1,
    };
    let dense = 10_000f32.to_bits();
    // Each 0x70e2 stores 10,000 as a 16-bit float. The second voxel lets light through
    // along the z axis, so it should count as translucent.
    let sheet = [[0x70e2_70e2, 0x70e2], [0x70e2_70e2, 0]];
    for (fit, [a, b], opaque) in [
        (Density::Uniform, [dense, 0], true),
        (Density::Uniform, [CELL[4], 0], false),
        (Density::Directional, sheet[0], true),
        (Density::Directional, sheet[1], false),
    ] {
        let mut record = CELL;
        (record[4], record[5]) = (a, b);
        // Give the finer level the opposite opacity to check that only the coarsest
        // nonempty level sets the model's solid flag.
        let mut other = CELL;
        if !opaque {
            (other[4], other[5]) = match fit {
                Density::Uniform => (dense, 0),
                Density::Directional => (sheet[0][0], sheet[0][1]),
            };
        }
        for compact in [false, true] {
            let fine = Level::pack(grid, fit, [(3, other)]).unwrap();
            let coarse = Level::pack(cluster_grid(grid), fit, [(0, record)]).unwrap();
            let voxels = Voxels::new([7; 16], vec![fine, coarse]).unwrap();
            let model = ModelFile::from_voxels(StoredVoxels::new(&voxels, compact)).unwrap();
            let solid = model.layout().parts[0].policy.opaque;
            assert_eq!(solid, opaque, "{fit:?}, {a:x} {b:x}");
        }
    }
}

#[test]
fn a_voxel_model_has_finite_bounds_without_reading_finer_levels() {
    // Each level contributes a different extreme. Neither fills the whole grid.
    let fine = Grid {
        dims: UVec3::splat(8),
        lower: Vec3::splat(-1.),
        edge: 1.,
    };
    let coarse = cluster_grid(fine);
    let data = Voxels::new(
        [7; 16],
        vec![
            Level::pack(fine, Density::Uniform, [(0, CELL)]).unwrap(),
            Level::pack(coarse, Density::Uniform, [(42, CELL)]).unwrap(),
        ],
    )
    .unwrap();
    let stored = StoredVoxels::new(&data, true);
    let source = MemoryRanges(saved(&stored).into());
    let model = pollster::block_on(ModelFile::open(Arc::new(source))).unwrap();
    assert!(model.layout().scene.placements.is_empty());
    let (low, high) = model.bounds().unwrap();
    assert_eq!((low, high), (Vec3::splat(-1.), Vec3::splat(5.)));
    let levels = model.voxels()[0].as_ref().unwrap().levels();
    assert!(levels[0].words().is_none());
    for (a, b) in levels.iter().filter_map(|level| level.entry.bounds) {
        assert!(low.cmple(a).all() && high.cmpge(b).all());
    }
}

#[test]
fn reject_damaged_models() {
    let bytes = saved(&StoredVoxels::new(&sample(false), false));
    for size in 0..bytes.len() {
        assert!(
            ModelFile::from_bytes(&bytes[..size]).is_err(),
            "accepted {size} bytes"
        );
    }
    for index in [0, 8, 24, 40, 60, 72, 76, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[index] ^= 1;
        assert!(
            ModelFile::from_bytes(&bad).is_err(),
            "accepted corrupt byte {index}"
        );
    }
}

#[test]
fn files_give_back_the_same_voxels() {
    for faint in [false, true] {
        let voxels = sample(faint);
        for compact in [false, true] {
            let stored = StoredVoxels::new(&voxels, compact);
            let model = ModelFile::from_bytes(&saved(&stored)).unwrap();
            assert_eq!(model.recipe().voxlets.widths(), [0.125, 0.25, 0.5]);
            assert_eq!(model.recipe().policy(None), model.layout().parts[0].policy);
            let back = model.voxels()[0].as_ref().unwrap();
            assert_eq!(back, &stored);
            let expected = (!compact).then(|| voxels.clone());
            assert_eq!(back.voxels(), expected);
        }
    }
}

#[test]
fn only_the_coarsest_voxels_keep_their_format() {
    for (faint, expected) in [(false, [true, true, false]), (true, [true, false, false])] {
        let stored = StoredVoxels::new(&sample(faint), true);
        let packed: Vec<_> = stored.levels().iter().map(StoredLevel::packed).collect();
        assert_eq!(packed, expected);
        assert_eq!(stored.coarsest(), if faint { 1 } else { 2 });
    }
}

#[test]
fn a_description_must_match_its_voxels() {
    let stored = StoredVoxels::new(&sample(false), false);
    let bytes = saved(&stored);
    let table = Table::decode(MAGIC, &bytes).unwrap();
    let build = |description: &[u8]| {
        StoredVoxels::from_description([7; 16], description, None, |k| {
            let section = table.sections[table.sections.len() - 1 - k];
            let range = section.range();
            let data = &bytes[range.start as usize..range.end as usize];
            Some((section, Some(data)))
        })
    };
    let good = stored.describe();
    assert_eq!(build(&good).unwrap(), stored);
    for i in 0..good.len() {
        let mut bad = good.clone();
        bad[i] ^= 1;
        assert!(build(&bad).is_err(), "byte {i}");
    }
}

#[test]
fn opening_leaves_the_finer_voxels_in_the_file() {
    for (faint, compact) in [(false, false), (false, true), (true, false), (true, true)] {
        let stored = StoredVoxels::new(&sample(faint), compact);
        let source: Arc<dyn RangeSource> = Arc::new(MemoryRanges(saved(&stored).into()));
        let model = pollster::block_on(ModelFile::open(source)).unwrap();
        let opened = model.voxels()[0].as_ref().unwrap();
        for (k, (a, b)) in opened.levels().iter().zip(stored.levels()).enumerate() {
            assert_eq!((a.entry, a.encoding), (b.entry, b.encoding));
            let ready = k >= stored.coarsest();
            assert_eq!(a.words(), b.words().filter(|_| ready));
            assert_eq!(a.unread() == 0, ready);
            let mut decoded = vec![];
            pollster::block_on(a.read())
                .unwrap()
                .decode(|part| decoded.extend_from_slice(part))
                .unwrap();
            assert_eq!(decoded, bytemuck::cast_slice::<_, u8>(b.words().unwrap()));
        }
        assert!(opened.voxels().is_none());
        assert!(model.to_bytes().is_err());
    }
}

#[test]
fn a_deferred_zstd_level_decodes_to_the_original_words() -> anyhow::Result<()> {
    // Repeated cells make the field large enough to compress and span multiple decode chunks.
    let grid = Grid {
        dims: UVec3::splat(16),
        lower: Vec3::ZERO,
        edge: 1.,
    };
    let fine = Level::pack(grid, Density::Uniform, (0..grid.cells()).map(|i| (i, CELL)))?;
    let coarse = Level::pack(cluster_grid(grid), Density::Uniform, [(0, CELL)])?;
    let voxels = Voxels::new([7; 16], vec![fine, coarse])?;
    let stored = StoredVoxels::new(&voxels, false);
    let bytes = saved(&stored);
    let table = Table::decode(MAGIC, &bytes)?;
    let section = table.sections.last().unwrap();
    assert_eq!(section.codec, Codec::Zstd);

    let model = pollster::block_on(ModelFile::open(Arc::new(MemoryRanges(bytes.into()))))?;
    let level = &model.voxels()[0].as_ref().unwrap().levels()[0];
    assert!(level.words().is_none());
    assert_eq!(level.unread(), section.stored);
    let mut decoded = Vec::new();
    pollster::block_on(level.read())?.decode(|chunk| decoded.extend_from_slice(chunk))?;
    let original = stored.levels()[0].words().unwrap();
    assert_eq!(decoded, bytemuck::cast_slice::<_, u8>(original));
    Ok(())
}

#[test]
fn streaming_requires_a_complete_coarse_level_but_defers_finer_damage() {
    use lodlets::file::container::{self, Content};

    let open =
        |bytes: Vec<u8>| pollster::block_on(ModelFile::open(Arc::new(MemoryRanges(bytes.into()))));
    let bytes = saved(&StoredVoxels::new(&sample(false), false));
    let table = Table::decode(MAGIC, &bytes).unwrap();
    let end = table.head as usize;
    assert!(open(bytes[..end - 1].to_vec()).is_err());
    let mut damaged = bytes.clone();
    damaged[end - 1] ^= 1;
    assert!(open(damaged).is_err());

    // The first byte of a finer level is never needed to open the file.
    let mut damaged = bytes.clone();
    damaged[end] ^= 1;
    let model = open(damaged.clone()).unwrap();
    assert!(
        model.voxels()[0].as_ref().unwrap().levels()[1]
            .words()
            .is_none()
    );
    let level = &model.voxels()[0].as_ref().unwrap().levels()[1];
    assert!(
        pollster::block_on(level.read())
            .unwrap()
            .decode(|_| {})
            .is_err()
    );
    assert!(ModelFile::from_bytes(&damaged).is_err());

    // A valid section directory alone does not guarantee a drawable model.
    let contents = table.sections.iter().map(|s| Content {
        kind: s.kind,
        index: s.index,
        bytes: s.decode(s.within(&bytes).unwrap()).unwrap().to_vec().into(),
    });
    let mut short = vec![];
    container::write((MAGIC, table.fingerprint), contents, 2, &mut short).unwrap();
    assert!(ModelFile::from_bytes(&short).is_err());
    assert!(open(short).is_err());
}

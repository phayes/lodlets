//! Settings for how models are drawn, for all cameras.
use bevy::prelude::Resource;

/// How the random pattern that voxels and fades are drawn with changes from frame to frame.
///
/// Voxels don't draw every pixel they cover, so that light can pass between leaves. The pattern
/// decides which ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LodSampling {
    /// Use [`Self::Temporal`] for cameras with temporal anti-aliasing, which smooths the
    /// pattern out, and [`Self::Instance`] for others.
    #[default]
    Auto,
    /// A new pattern in every frame.
    Temporal,
    /// The same pattern in every frame. It moves with each object.
    Instance,
    /// The same pattern in every frame, fixed to the screen. For comparing images.
    Screen,
}

/// Whether to reuse the shadows of models across frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadowCache {
    /// Reuse model shadows across frames. After two matching frames, the renderer can save
    /// a map for later use. All cameras share 128 MiB of GPU memory for stored shadows.
    ///
    /// For shadow maps that follow the camera, the renderer can store extra space around the
    /// edges. As the camera moves, most frames can read a different part of the stored map.
    /// A frame that redraws a map takes longer than others. Turning the light, changing its coverage or changing
    /// the map resolution requires a redraw.
    ///
    /// During camera movement, shadows may briefly lag behind models that fade out or switch
    /// from triangles to voxels (3D pixels).
    ///
    /// Choose [`Self::Off`] if your custom [material](crate::LodModelMaterials) uses Bevy's
    /// `view` in a shadow shader to turn pixel coordinates into world positions. It describes
    /// the current shadow map, which can cover less ground than the stored layer.
    #[default]
    Auto,
    /// Draw all shadows in every frame.
    Off,
}

/// How cameras draw [`LodModel`](crate::LodModel)s. For detail, see
/// [`LodQuality`](crate::LodQuality). For memory, see
/// [`LodModelSettings`](crate::LodModelSettings).
#[derive(Resource, Clone, Copy, Debug)]
pub struct LodDrawSettings {
    /// Applies to cameras. Shadows always use [`LodSampling::Instance`].
    pub sampling: LodSampling,
    pub shadow_cache: ShadowCache,
    /// Stop looking for voxels behind meshes that are already drawn. This never changes the
    /// image and is usually faster. Defaults to true.
    pub opaque_depth_clipping: bool,
    /// Limits how many passes the camera uses to draw voxels. The default (`None`) allows
    /// one pass on Metal and up to four elsewhere. The limit is capped at eight.
    ///
    /// Enable [`Self::opaque_depth_clipping`] to use multiple passes. Drawing nearby
    /// voxels first lets later passes skip work hidden behind them. This can speed up crowded
    /// scenes, but extra passes can slow down other scenes, especially on Apple GPUs.
    ///
    /// Use `Some(1)` to draw nearby voxels first in a single pass. Use `Some(0)` to skip sorting
    /// by distance, even for shadow maps. The image should look the same apart from small
    /// rounding differences.
    pub voxel_passes: Option<usize>,
}

impl Default for LodDrawSettings {
    fn default() -> Self {
        Self {
            sampling: LodSampling::Auto,
            shadow_cache: ShadowCache::Auto,
            opaque_depth_clipping: true,
            voxel_passes: None,
        }
    }
}

impl LodSampling {
    /// Replaces [`Self::Auto`]. Pass whether the camera uses temporal anti-aliasing.
    pub(crate) fn resolve(self, temporal: bool) -> Self {
        match self {
            Self::Auto if temporal => Self::Temporal,
            Self::Auto => Self::Instance,
            own => own,
        }
    }
}

#[test]
fn automatic_sampling_depends_on_the_camera() {
    use LodSampling::*;
    for (own, still, temporal) in [
        (Auto, Instance, Temporal),
        (Temporal, Temporal, Temporal),
        (Instance, Instance, Instance),
        (Screen, Screen, Screen),
    ] {
        assert_eq!(own.resolve(false), still);
        assert_eq!(own.resolve(true), temporal);
    }
}

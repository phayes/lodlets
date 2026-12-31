use super::*;

/// Spatial locality of successive triangles in the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    /// A short run is already much smaller than the spans between distant runs.
    Tight,
    /// Partition each batch with the adjacency-based clusterizer.
    Local,
    /// Neighbouring faces span as much space as unrelated ones.
    Scattered,
    /// Faces jump between regions, but consecutive vertices stay close.
    ByVertex,
}

impl Order {
    pub(super) fn needs_sort(self) -> bool {
        matches!(self, Self::ByVertex | Self::Scattered)
    }
}

/// Compare a run of 64 triangles with a vertex from a distant run. Sample
/// throughout the index buffer. Also sample neighbouring vertex IDs to see
/// if sorting by index would keep nearby triangles together.
/// This is only called after validation and with at least 65,536 triangles.
pub(super) fn classify(
    indices: &[u32],
    p: Positions<'_>,
    ctx: &mut Context<'_>,
) -> Result<Order, Error> {
    const SAMPLES: usize = 128;
    const BLOCK: usize = 64 * 3;
    let start = |i: usize| i * (indices.len() / BLOCK - 1) / (SAMPLES - 1) * BLOCK;
    let position = |index: u32| p.get(index as usize).ok_or(Error::IndexOutOfBounds);
    ctx.tick(SAMPLES * (BLOCK + 2))?;
    let mut tight = 0;
    let mut scattered = 0;
    let mut tight_vertices = 0;
    for i in 0..SAMPLES {
        let first = start(i);
        let origin = position(indices[first])?;
        let other = position(indices[start((i + 53) % SAMPLES)])?;
        let (mut low, mut high) = (origin, origin);
        for &v in &indices[first + 1..first + BLOCK] {
            let xyz = position(v)?;
            for a in 0..3 {
                low[a] = low[a].min(xyz[a]);
                high[a] = high[a].max(xyz[a]);
            }
        }
        let span = |a: [f32; 3], b: [f32; 3]| {
            (0..3)
                .map(|k| (a[k] as f64 - b[k] as f64).abs())
                .fold(0f64, f64::max)
        };
        let local = span(low, high);
        let distant = span(origin, other);
        let v = indices[first];
        if v.abs_diff(indices[first + 1]) <= 64 && v.abs_diff(indices[first + 2]) <= 64 {
            if let Some(next) = p.get((v ^ 31) as usize) {
                tight_vertices += usize::from(span(origin, next) * 8. <= distant);
            }
        }
        tight += usize::from(local * 16. <= distant);
        scattered += usize::from(local > distant);
    }
    Ok(if tight >= SAMPLES * 7 / 8 {
        Order::Tight
    } else if scattered >= SAMPLES * 3 / 4 {
        if tight_vertices >= SAMPLES * 7 / 8 && p.len() <= indices.len() && p.len() <= 1 << 30 {
            Order::ByVertex
        } else {
            Order::Scattered
        }
    } else {
        Order::Local
    })
}

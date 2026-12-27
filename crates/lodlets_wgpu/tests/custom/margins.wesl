import lodlets::scene::{Instance, extent, pack_margins};
// Pairs of empty cell counts below and above the voxels.
@group(0) @binding(5) var<storage,read> counts: array<array<vec4u, 2>>;
@group(0) @binding(6) var<storage,read_write> cells: array<u32>;

// Return the range of cells that rays visit in a grid of 4096 cells per axis.
@compute @workgroup_size(1)
fn probe() {
    for (var i=0u; i<arrayLength(&counts); i++) {
        var item=Instance();
        item.edge=0.5;
        item.dims=vec3u(4096u);
        item.margins=pack_margins(counts[i][0].xyz,counts[i][1].xyz);
        let own=extent(item);
        for (var axis=0u; axis<3u; axis++) {
            cells[6u*i+axis]=u32(2.*own.low[axis]);
            cells[6u*i+3u+axis]=u32(2.*own.high[axis]);
        }
    }
}

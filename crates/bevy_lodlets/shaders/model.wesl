// Draw a combined model's voxels into Bevy's G-buffer and shadow maps.
import package::bevy::{DepthOutput, gbuffer, lighting_id};
import lodlets::draw::voxlets::{Box, VoxelHit, box_corner, camera_hit, drawn_depth, shadow_hit};
import lodlets::voxlets::items;
import lodlets::scene::WIREFRAME;
@if(study) import lodlets::draw::voxlets::view_words;
@if(recolor) import lodlets::scene::PAINTED_VOXELS;

// With the feature `recolor`, append an app's `recolor` to the compiled shader:
//     fn recolor(
//         color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
//     ) -> vec3f
@if(recolor) @group(3) @binding(0) var<uniform> values: array<vec4f, 4>;

@vertex
fn corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

@if(early_depth) @fragment @early_depth_test(less_equal)
fn camera(in: Box) -> DepthOutput { @if(study) skip(in); return output(in, camera_hit(in, 0.)); }
@if(!early_depth) @fragment
fn camera(in: Box) -> DepthOutput { @if(study) skip(in); return output(in, camera_hit(in, 0.)); }

// Stops rays at surfaces that are already drawn.
@if(early_depth) @fragment @early_depth_test(less_equal)
fn clipped(in: Box) -> DepthOutput { @if(study) skip(in); return output(in, camera_hit(in, drawn_depth(in))); }
@if(!early_depth) @fragment
fn clipped(in: Box) -> DepthOutput { @if(study) skip(in); return output(in, camera_hit(in, drawn_depth(in))); }

@if(study)
fn skip(in:Box) {
    let count=view_words(in).x;
    if count>1u && (u32(in.at.x)+3u*u32(in.at.y))%10u<count { discard; }
}

fn output(in: Box, hit: VoxelHit) -> DepthOutput {
    let n = hit.surface.normal;
    var color = hit.surface.color;
    @if(recolor)
    if (items[in.item].flags & PAINTED_VOXELS) == 0u {
        color = max(recolor(color, hit.world, n, items[in.item].custom, values), vec3f());
    }
    let item = items[in.item];
    if (item.flags & WIREFRAME) != 0u {
        // A sample may lie inside a translucent cell. Backtrack to the entry
        // face, where the second closest grid plane is the closest edge.
        let local = (item.inv * vec4f(hit.world, 1.)).xyz;
        let cell = fract((local - item.lower) / item.edge);
        let dir = normalize(in.far.xyz * in.near.w - in.near.xyz * in.far.w);
        let travel = select(1. - cell, cell, dir >= vec3f(0.)) / max(abs(dir), vec3f(1e-8));
        let face = cell - dir * min(travel.x, min(travel.y, travel.z));
        let d = min(face, 1. - face);
        let edge = max(min(d.x, d.y), min(d.z, max(d.x, d.y)));
        color = mix(vec3f(0.01, 0.03, 0.05), vec3f(0.22, 0.67, 0.84), smoothstep(0.015, 0.045, edge));
    }
    var words = gbuffer(color, hit.surface);
    @if(study)
    if view_words(in).x==1u {
        let local=(item.inv*vec4f(hit.world,1.)).xyz;
        let cell=vec3u(max((local-item.lower)/item.edge,vec3f(0.)));
        words.x=((item.seed*2654435761u) ^ (cell.x*73856093u) ^ (cell.y*19349663u) ^ (cell.z*83492791u) ^ bitcast<u32>(item.edge)) | 1u;
    }
    return DepthOutput(hit.depth, words, lighting_id(hit.surface), vec4f(n * 0.5 + 0.5, 1.), hit.motion);
}

@if(early_depth) @fragment @early_depth_test(less_equal)
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
@if(!early_depth) @fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }

// One header word followed by rows of four to seven words. Matches Rust VertexFormat.
public const FLAT_NORMAL: u32 = 0x80008000u;
public fn stride(header: u32) -> u32 { return header & 15u; }
public fn row(header: u32, index: u32) -> u32 { return 1u + stride(header) * index; }
public fn wide(header: u32) -> bool { return (header & 16u) != 0u; }
public fn tangents(header: u32) -> bool { return (header & 32u) != 0u; }

fn signs(p: vec2f) -> vec2f {
    return select(vec2f(1.), vec2f(-1.), p < vec2f(0.));
}

// Octahedral directions. Leave the most negative pair for a missing attribute.
// The upper bit of a tangent carries the sign of the bitangent.
public fn pack_direction(v: vec3f, tangent: bool) -> u32 {
    if dot(v, v) <= 1e-20 { return FLAT_NORMAL; }
    let a = abs(v);
    let n = v / max(a.x, max(a.y, a.z));
    let p = n.xy / dot(abs(n), vec3f(1.));
    let q = select(p, (vec2f(1.) - abs(p.yx)) * signs(p), n.z < 0.);
    let bits = vec2i(round(q * vec2f(32767., select(32767., 16383., tangent))));
    let mask = select(65535u, 32767u, tangent);
    return (u32(bits.x) & 65535u) | ((u32(bits.y) & mask) << 16u);
}

public fn direction(word: u32, tangent: bool) -> vec3f {
    if word == FLAT_NORMAL { return vec3f(0.); }
    let bits = bitcast<i32>(word);
    let x = f32(extractBits(bits, 0u, 16u)) / 32767.;
    let y = f32(extractBits(bits, 16u, select(16u, 15u, tangent))) / select(32767., 16383., tangent);
    let p = vec2f(x, y);
    let z = 1. - abs(x) - abs(y);
    return normalize(vec3f(p + signs(p) * min(0., z), z));
}

// Shared by Bevy materials at runtime and the voxel and far shaders at build time.
const LEAF_PASS = 2u;
const TINTED = 1u << 27u;
const TINT_MASK = 15u | (15u << 9u) | (15u << 18u);

fn encode_transmission(words: vec4u, amount: f32, tint: vec3f) -> vec4u {
    var result = words;
    let code = u32(round(saturate(amount) * 255.));
    // Use clearcoat roughness and spare flag bits. Keep coat strength at zero
    // for other readers, including screen space reflections.
    result.z = (words.z & 0x00ffffffu) | (code << 28u);
    result.w = (words.w & 0x07ffffffu) | ((code >> 4u) << 28u);
    if any(tint != vec3f(1.)) {
        // For tinted leaves share the RGB9E5 mantissas between tint and glow.
        let v = vec3u(round(saturate(tint) * 15.));
        result.y = (words.y & ~TINT_MASK) | v.x | (v.y << 9u) | (v.z << 18u);
        result.w |= TINTED;
    }
    return result;
}

fn transmission_tint(word: u32) -> vec3f {
    let v = vec3u(word, word >> 9u, word >> 18u) & vec3u(15u);
    return vec3f(v) / 15.;
}

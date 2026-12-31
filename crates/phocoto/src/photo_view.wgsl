struct Look {
    // Corners in clip space: left, top, right, bottom.
    rect: vec4f,
    // Texture movement along the width (xy) and height (zw) of the result.
    along: vec4f,
    // Texture position of the top left corner (xy) and size of a texel (zw).
    origin: vec4f,
    // Brightness gain, contrast, saturation, warmth.
    tone: vec4f,
    // Background colour, and whether it is used.
    fill: vec4f,
    // Sharpness, samples per axis, checkerboard size, whether the target converts to sRGB.
    extra: vec4f,
    checker_a: vec4f,
    checker_b: vec4f,
};

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var smooth_sampler: sampler;

struct Corner {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn corner(@builtin(vertex_index) index: u32) -> Corner {
    let at = vec2f(f32(index & 1u), f32(index >> 1u));
    var out: Corner;
    out.position = vec4f(mix(look.rect.xy, look.rect.zw, at), 0.0, 1.0);
    out.uv = look.origin.xy + look.along.xy * at.x + look.along.zw * at.y;
    return out;
}

fn texel(uv: vec2f) -> vec4f {
    if look.checker_a.w > 0.5 {
        return textureSampleLevel(picture, smooth_sampler, uv, 0.0);
    }
    let dims_u = textureDimensions(picture);
    let dims = vec2f(f32(dims_u.x), f32(dims_u.y));
    let max_coord = vec2i(i32(dims_u.x) - 1, i32(dims_u.y) - 1);
    let coord = max(uv * dims - 0.5, vec2f(0.0));
    let base = vec2i(floor(coord));
    let frac = coord - vec2f(base);
    let p00 = clamp(base, vec2i(0), max_coord);
    let p10 = clamp(base + vec2i(1, 0), vec2i(0), max_coord);
    let p01 = clamp(base + vec2i(0, 1), vec2i(0), max_coord);
    let p11 = clamp(base + vec2i(1, 1), vec2i(0), max_coord);
    let c00 = textureLoad(picture, p00, 0);
    let c10 = textureLoad(picture, p10, 0);
    let c01 = textureLoad(picture, p01, 0);
    let c11 = textureLoad(picture, p11, 0);
    let w00 = (1.0 - frac.x) * (1.0 - frac.y);
    let w10 = frac.x * (1.0 - frac.y);
    let w01 = (1.0 - frac.x) * frac.y;
    let w11 = frac.x * frac.y;
    let a00 = c00.a * w00;
    let a10 = c10.a * w10;
    let a01 = c01.a * w01;
    let a11 = c11.a * w11;
    let alpha = a00 + a10 + a01 + a11;
    if alpha <= 1e-5 {
        return vec4f(0.0);
    }
    let rgb = (c00.rgb * a00 + c10.rgb * a10 + c01.rgb * a01 + c11.rgb * a11) / alpha;
    return vec4f(rgb, alpha);
}

fn curve(input: f32) -> f32 {
    let gain = look.tone.x;
    let contrast = look.tone.y;
    var value = clamp(input, 0.0, 1.0);
    value = gain * value / (1.0 + (gain - 1.0) * value);
    if contrast >= 0.0 {
        let steep = value * value * (3.0 - 2.0 * value);
        return value + (steep - value) * contrast;
    }
    return value + (0.5 - value) * contrast * -0.6;
}

fn adjusted(color: vec3f) -> vec3f {
    let warmth = look.tone.w;
    let toned = vec3f(
        curve(color.r * (1.0 + 0.2 * warmth)),
        curve(color.g),
        curve(color.b * (1.0 - 0.2 * warmth)),
    );
    let grey = dot(toned, vec3f(0.2126, 0.7152, 0.0722));
    return clamp(mix(vec3f(grey), toned, 1.0 + look.tone.z), vec3f(0.0), vec3f(1.0));
}

// Averages several samples when the photo is shown smaller than it is.
fn sampled(uv: vec2f, right: vec2f, down: vec2f) -> vec4f {
    let count = i32(look.extra.y);
    if count <= 1 {
        return texel(uv);
    }
    var sum = vec4f(0.0);
    for (var y = 0; y < count; y++) {
        for (var x = 0; x < count; x++) {
            let offset = (vec2f(f32(x), f32(y)) + 0.5) / f32(count) - 0.5;
            let color = texel(uv + right * offset.x + down * offset.y);
            sum += vec4f(color.rgb * color.a, color.a);
        }
    }
    return vec4f(sum.rgb / max(sum.a, 1e-5), sum.a / f32(count * count));
}

fn blurred(uv: vec2f) -> vec3f {
    let size = look.origin.zw;
    var sum = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let weight = f32((2 - abs(x)) * (2 - abs(y)));
            sum += texel(uv + vec2f(f32(x), f32(y)) * size).rgb * weight;
        }
    }
    return sum / 16.0;
}

fn to_linear(color: vec3f) -> vec3f {
    let low = color / 12.92;
    let high = pow((color + 0.055) / 1.055, vec3f(2.4));
    return select(high, low, color <= vec3f(0.04045));
}

@fragment
fn paint(in: Corner) -> @location(0) vec4f {
    var color = sampled(in.uv, dpdx(in.uv), dpdy(in.uv));
    if look.extra.x > 0.0 {
        let sharp = color.rgb + (color.rgb - blurred(in.uv)) * look.extra.x;
        color = vec4f(sharp, color.a);
    }
    var result = adjusted(color.rgb);
    if color.a < 1.0 {
        var behind = look.fill.rgb;
        if look.fill.a == 0.0 {
            let cell = vec2i(floor(in.position.xy / look.extra.z));
            let even = ((cell.x + cell.y) & 1) == 0;
            behind = select(look.checker_b.rgb, look.checker_a.rgb, even);
        }
        result = mix(behind, result, color.a);
    }
    if look.extra.w > 0.0 {
        result = to_linear(result);
    }
    return vec4f(result, 1.0);
}

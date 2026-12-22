struct Params {
    width: u32, height: u32, words: u32, border: u32,
    ksize_x: u32, anchor_x: u32, ksize_y: u32, anchor_y: u32,
    off_x: u32, off_y: u32,
    op: u32, level: u32, runs: u32, off_runs: u32,
    in_step: u32, pad0: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> table: array<u32>;
@group(0) @binding(2) var<storage, read> src: array<u32>;
@group(0) @binding(3) var<storage, read_write> work: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;

fn src_pixel(y: u32, x: u32) -> u32 {
    let i = y * P.in_step + x;
    return (src[i >> 2u] >> ((i & 3u) * 8u)) & 255u;
}

fn border_index(p: i32, n: i32) -> i32 {
    if (p >= 0 && p < n) {
        return p;
    }
    if (P.border == 1u) {
        return clamp(p, 0, n - 1);
    }
    if (P.border == 2u || P.border == 4u) {
        if (n == 1) {
            return 0;
        }
        let delta = select(0, 1, P.border == 4u);
        var q = p;
        loop {
            if (q < 0) {
                q = -q - 1 + delta;
            } else {
                q = n - 1 - (q - n) - delta;
            }
            if (q >= 0 && q < n) {
                break;
            }
        }
        return q;
    }
    return -1;
}

const TILE: u32 = 256u;
const LINE: u32 = 2048u;
var<workgroup> line: array<u32, LINE>;

fn float_pass(group: vec3<u32>, local: u32, columns: bool) {
    let length = select(P.width, P.height, columns);
    let ksize = select(P.ksize_x, P.ksize_y, columns);
    let anchor = select(P.anchor_x, P.anchor_y, columns);
    let toff = select(P.off_x, P.off_y, columns);
    let start = group.x * TILE;
    let first = i32(start) - i32(anchor);
    let offset = (group.y / P.in_step) * P.words + group.y % P.in_step;
    var sum = vec4<f32>(0.0);
    for (var base = 0u; base < ksize; base += LINE - TILE + 1u) {
        let count = min(ksize - base, LINE - TILE + 1u);
        for (var i = local; i < TILE + count - 1u; i += 64u) {
            let at = u32(border_index(first + i32(base + i), i32(length)));
            if (columns) {
                line[i] = work[group.y * P.height + at];
            } else {
                line[i] = src[offset + at * P.in_step];
            }
        }
        workgroupBarrier();
        for (var k = 0u; k < count; k++) {
            let i = k + local;
            let values = vec4<u32>(line[i], line[i + 64u], line[i + 128u], line[i + 192u]);
            sum = fma(bitcast<vec4<f32>>(values), vec4<f32>(bitcast<f32>(table[toff + base + k])), sum);
        }
        workgroupBarrier();
    }
    for (var j = 0u; j < 4u; j++) {
        let at = start + local + j * 64u;
        if (at < length) {
            if (columns) {
                dst[at * P.words + group.y] = bitcast<u32>(sum[j]);
            } else {
                let x = at * P.in_step + group.y % P.in_step;
                work[x * P.height + group.y / P.in_step] = bitcast<u32>(sum[j]);
            }
        }
    }
}

@compute @workgroup_size(64)
fn float_rows(@builtin(workgroup_id) group: vec3<u32>,
              @builtin(local_invocation_index) local: u32) {
    float_pass(group, local, false);
}

fn four_values(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(line[i], line[i + 64u], line[i + 128u], line[i + 192u]));
}

fn symmetric_columns(group: vec3<u32>, local: u32) {
    let start = group.x * TILE;
    let mid = P.anchor_y;
    let toff = P.off_y;
    let span = LINE / 2u;
    let offset = group.y * P.height;
    var sum = vec4<f32>(0.0);
    for (var base = 0u; base <= mid; base += span - TILE + 1u) {
        let end = min(base + span - TILE, mid);
        for (var i = local; i < TILE + end - base; i += 64u) {
            let y = i32(start + i);
            let above = u32(border_index(y - i32(end), i32(P.height)));
            let below = u32(border_index(y + i32(base), i32(P.height)));
            line[i] = work[offset + above];
            line[i + span] = work[offset + below];
        }
        workgroupBarrier();
        if (base == 0u) {
            sum = four_values(local + span) * bitcast<f32>(table[toff + mid]);
        }
        for (var k = max(1u, base); k <= end; k++) {
            let pair = four_values(local + end - k) + four_values(local + span + k - base);
            sum = fma(pair, vec4<f32>(bitcast<f32>(table[toff + mid + k])), sum);
        }
        workgroupBarrier();
    }
    for (var j = 0u; j < 4u; j++) {
        let y = start + local + j * 64u;
        if (y < P.height) {
            dst[y * P.words + group.y] = bitcast<u32>(sum[j]);
        }
    }
}

@compute @workgroup_size(64)
fn float_columns(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_index) local: u32) {
    if (P.op == 1u) {
        symmetric_columns(group, local);
    } else {
        float_pass(group, local, true);
    }
}

@compute @workgroup_size(64)
fn color_rows(@builtin(workgroup_id) group: vec3<u32>,
              @builtin(local_invocation_index) local: u32) {
    let y = group.y / 3u;
    let channel = group.y % 3u;
    let base = group.x * TILE;
    let first = i32(base) - i32(P.anchor_x);
    for (var i = local; i < TILE + P.ksize_x - 1u; i += 64u) {
        let x = border_index(first + i32(i), i32(P.width));
        line[i] = src_pixel(y, u32(x) * 3u + channel);
    }
    workgroupBarrier();
    let pos = vec4<u32>(0u, 64u, 128u, 192u) + vec4<u32>(local);
    var sums = vec4<u32>(0u);
    for (var k = 0u; k < P.ksize_x; k++) {
        let i = pos + vec4<u32>(k);
        sums += vec4<u32>(line[i.x], line[i.y], line[i.z], line[i.w]) * table[k];
    }
    workgroupBarrier();
    for (var j = 0u; j < 4u; j++) {
        line[pos[j]] = sums[j];
    }
    workgroupBarrier();
    for (var j = 0u; j < 2u; j++) {
        let i = (local + j * 64u) * 2u;
        if (base + i < P.width) {
            let offset = ((base + i) / 2u * 3u + channel) * P.height + y;
            work[offset] = line[i] | (line[i + 1u] << 16u);
        }
    }
}

@compute @workgroup_size(64)
fn color_columns(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_index) local: u32) {
    let word = group.y;
    let start = group.x * 128u;
    let first = i32(start) - i32(P.anchor_x);
    let i4 = word * 4u + vec4<u32>(0u, 1u, 2u, 3u);
    let x4 = i4 / vec4<u32>(3u);
    let addr = min(x4 / vec4<u32>(2u) * 3u + i4 % vec4<u32>(3u), vec4<u32>(P.off_y - 1u));
    let shift = (x4 & vec4<u32>(1u)) * 16u;
    let span = 512u;
    var s0 = vec4<u32>(0u);
    var s1 = vec4<u32>(0u);
    for (var base = 0u; base < P.ksize_x; base += span - 128u + 1u) {
        let count = min(P.ksize_x - base, span - 128u + 1u);
        for (var i = local; i < 128u + count - 1u; i += 64u) {
            let row = u32(border_index(first + i32(base + i), i32(P.height)));
            line[i] = work[addr.x * P.height + row];
            line[span + i] = work[addr.y * P.height + row];
            line[2u * span + i] = work[addr.z * P.height + row];
            line[3u * span + i] = work[addr.w * P.height + row];
        }
        workgroupBarrier();
        for (var k = 0u; k < count; k++) {
            let w = table[base + k];
            let p0 = local + k;
            let p1 = p0 + 64u;
            let l0 = vec4<u32>(line[p0], line[span + p0], line[2u * span + p0], line[3u * span + p0]);
            let l1 = vec4<u32>(line[p1], line[span + p1], line[2u * span + p1], line[3u * span + p1]);
            s0 += ((l0 >> shift) & vec4<u32>(65535u)) * w;
            s1 += ((l1 >> shift) & vec4<u32>(65535u)) * w;
        }
        workgroupBarrier();
    }
    let v0 = (s0 + vec4<u32>(32768u)) >> vec4<u32>(16u);
    let v1 = (s1 + vec4<u32>(32768u)) >> vec4<u32>(16u);
    let y0 = start + local;
    if (y0 < P.height) {
        dst[y0 * P.words + word] = v0.x | (v0.y << 8u) | (v0.z << 16u) | (v0.w << 24u);
    }
    let y1 = y0 + 64u;
    if (y1 < P.height) {
        dst[y1 * P.words + word] = v1.x | (v1.y << 8u) | (v1.z << 16u) | (v1.w << 24u);
    }
}

@compute @workgroup_size(64)
fn blur_rows(@builtin(workgroup_id) group: vec3<u32>,
             @builtin(local_invocation_index) local: u32) {
    let y = group.y;
    let base = group.x * TILE;
    let first = i32(base) - i32(P.anchor_x);
    let count = TILE + P.ksize_x - 1u;
    for (var i = local; i < count; i += 64u) {
        let x = border_index(first + i32(i), i32(P.width));
        var value = 0u;
        if (x >= 0) {
            value = src_pixel(y, u32(x));
        }
        line[i] = value;
    }
    workgroupBarrier();
    var sums = vec4<u32>(0u);
    for (var k = 0u; k < P.ksize_x; k++) {
        let w = table[P.off_x + k];
        let i = local + k;
        sums += w * vec4<u32>(line[i], line[i + 64u], line[i + 128u], line[i + 192u]);
    }
    workgroupBarrier();
    for (var c = 0u; c < 4u; c++) {
        line[local + c * 64u] = sums[c];
    }
    workgroupBarrier();
    for (var c = 0u; c < 2u; c++) {
        let i = (local + c * 64u) * 2u;
        let pair = (base + i) >> 1u;
        if (pair < P.words * 2u) {
            let lo = select(0u, line[i], base + i < P.width);
            let hi = select(0u, line[i + 1u], base + i + 1u < P.width);
            work[pair * P.height + y] = lo | (hi << 16u);
        }
    }
}

@compute @workgroup_size(64)
fn blur_columns(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(local_invocation_index) local: u32) {
    let word = group.y;
    let start = group.x * TILE;
    let first = i32(start) - i32(P.anchor_y);
    let span = LINE / 2u;
    let base0 = word * 2u * P.height;
    let base1 = base0 + P.height;
    var s0 = vec4<u32>(0u);
    var s1 = vec4<u32>(0u);
    var s2 = vec4<u32>(0u);
    var s3 = vec4<u32>(0u);
    for (var base = 0u; base < P.ksize_y; base += span - TILE + 1u) {
        let count = min(P.ksize_y - base, span - TILE + 1u);
        for (var i = local; i < TILE + count - 1u; i += 64u) {
            let row = border_index(first + i32(base + i), i32(P.height));
            var v0 = 0u;
            var v1 = 0u;
            if (row >= 0) {
                v0 = work[base0 + u32(row)];
                v1 = work[base1 + u32(row)];
            }
            line[i] = v0;
            line[span + i] = v1;
        }
        workgroupBarrier();
        for (var k = 0u; k < count; k++) {
            let w = table[P.off_y + base + k];
            let i = local + k;
            let p0 = vec4<u32>(line[i], line[i + 64u], line[i + 128u], line[i + 192u]);
            let p1 = vec4<u32>(line[span + i], line[span + i + 64u],
                               line[span + i + 128u], line[span + i + 192u]);
            s0 += w * (p0 & vec4<u32>(65535u));
            s1 += w * (p0 >> vec4<u32>(16u));
            s2 += w * (p1 & vec4<u32>(65535u));
            s3 += w * (p1 >> vec4<u32>(16u));
        }
        workgroupBarrier();
    }
    let r0 = min((s0 + vec4<u32>(32768u)) >> vec4<u32>(16u), vec4<u32>(255u));
    let r1 = min((s1 + vec4<u32>(32768u)) >> vec4<u32>(16u), vec4<u32>(255u));
    let r2 = min((s2 + vec4<u32>(32768u)) >> vec4<u32>(16u), vec4<u32>(255u));
    let r3 = min((s3 + vec4<u32>(32768u)) >> vec4<u32>(16u), vec4<u32>(255u));
    for (var j = 0u; j < 4u; j++) {
        let y = start + local + j * 64u;
        if (y < P.height) {
            dst[y * P.words + word] = r0[j] | (r1[j] << 8u) | (r2[j] << 16u) | (r3[j] << 24u);
        }
    }
}

fn combine(a: u32, b: u32) -> u32 {
    return select(max(a, b), min(a, b), P.op == 0u);
}

fn level_pixel(level: u32, y: u32, x: u32) -> u32 {
    if (level == 0u) {
        return src_pixel(y, x);
    }
    let i = y * P.words * 4u + x;
    let plane = P.words * P.height;
    return (work[(level - 1u) * plane + (i >> 2u)] >> ((i & 3u) * 8u)) & 255u;
}

fn build_level(word: u32, y: u32, down: bool) {
    let reach = 1u << (P.level - 1u);
    var packed = 0u;
    for (var c = 0u; c < 4u; c++) {
        let x = word * 4u + c;
        if (x < P.width) {
            var value = level_pixel(P.level - 1u, y, x);
            if (down && y + reach < P.height) {
                value = combine(value, level_pixel(P.level - 1u, y + reach, x));
            } else if (!down && x + reach < P.width) {
                value = combine(value, level_pixel(P.level - 1u, y, x + reach));
            }
            packed |= value << (c * 8u);
        }
    }
    work[(P.level - 1u) * P.words * P.height + y * P.words + word] = packed;
}
@compute @workgroup_size(64)
fn morph_level(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.words && id.y < P.height) {
        build_level(id.x, id.y, false);
    }
}
@compute @workgroup_size(64)
fn morph_level_down(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.words && id.y < P.height) {
        build_level(id.x, id.y, true);
    }
}

@compute @workgroup_size(64)
fn morph_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.x;
    let y = id.y;
    if (word >= P.words || y >= P.height) {
        return;
    }
    let neutral = select(0u, 255u, P.op == 0u);
    var result = vec4<u32>(neutral);
    let width = i32(P.width);
    for (var r = 0u; r < P.runs; r++) {
        let row = i32(y) + bitcast<i32>(table[P.off_runs + 3u * r]);
        if (row < 0 || row >= i32(P.height)) {
            continue;
        }
        let first = bitcast<i32>(table[P.off_runs + 3u * r + 1u]);
        let last = bitcast<i32>(table[P.off_runs + 3u * r + 2u]);
        for (var c = 0u; c < 4u; c++) {
            let x = i32(word * 4u + c);
            let low = max(x + first, 0);
            let high = min(x + last, width - 1);
            if (low > high) {
                continue;
            }
            let level = firstLeadingBit(u32(high - low + 1));
            let value = combine(level_pixel(level, u32(row), u32(low)),
                                level_pixel(level, u32(row), u32(high) + 1u - (1u << level)));
            result[c] = combine(result[c], value);
        }
    }
    dst[y * P.words + word] =
        result.x | (result.y << 8u) | (result.z << 16u) | (result.w << 24u);
}

@compute @workgroup_size(64)
fn morph_apply_down(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.x;
    let y = id.y;
    if (word >= P.words || y >= P.height) {
        return;
    }
    let low = max(i32(y) - i32(P.anchor_y), 0);
    let high = min(i32(y) - i32(P.anchor_y) + i32(P.ksize_y) - 1, i32(P.height) - 1);
    var result = vec4<u32>(select(0u, 255u, P.op == 0u));
    if (low <= high) {
        let level = firstLeadingBit(u32(high - low + 1));
        let other = u32(high) + 1u - (1u << level);
        for (var c = 0u; c < 4u; c++) {
            let x = word * 4u + c;
            if (x < P.width) {
                result[c] = combine(level_pixel(level, u32(low), x), level_pixel(level, other, x));
            }
        }
    }
    dst[y * P.words + word] =
        result.x | (result.y << 8u) | (result.z << 16u) | (result.w << 24u);
}

fn float_key(bits: u32) -> u32 {
    return bits ^ select(0x80000000u, 0xffffffffu, bits >= 0x80000000u);
}

fn float_value(level: u32, at: u32) -> u32 {
    if (level == 0u) {
        return float_key(src[at]);
    }
    return work[(level - 1u) * P.width * P.height + at];
}

@compute @workgroup_size(64)
fn float_level(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.width) {
        return;
    }
    let at = id.y * P.width + id.x;
    let reach = 1u << (P.level - 1u);
    var value = float_value(P.level - 1u, at);
    if (id.x + reach < P.width) {
        value = combine(value, float_value(P.level - 1u, at + reach));
    }
    work[(P.level - 1u) * P.width * P.height + at] = value;
}

@compute @workgroup_size(64)
fn float_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.width) {
        return;
    }
    var value = select(0x00800000u, 0xff7fffffu, P.op == 0u);
    for (var i = 0u; i < P.runs; i++) {
        let y = i32(id.y) + bitcast<i32>(table[3u * i]);
        if (y < 0 || y >= i32(P.height)) {
            continue;
        }
        let lo = max(i32(id.x) + bitcast<i32>(table[3u * i + 1u]), 0);
        let hi = min(i32(id.x) + bitcast<i32>(table[3u * i + 2u]), i32(P.width) - 1);
        if (hi < lo) {
            continue;
        }
        let level = firstLeadingBit(u32(hi - lo + 1));
        let row = u32(y) * P.width;
        let left = float_value(level, row + u32(lo));
        let right = float_value(level, row + u32(hi + 1) - (1u << level));
        value = combine(value, combine(left, right));
    }
    dst[id.y * P.width + id.x] = value ^ select(0xffffffffu, 0x80000000u, value >= 0x80000000u);
}

fn sample_float(xy: vec2<i32>) -> f32 {
    let last = vec2<i32>(i32(P.width) - 1, i32(P.height) - 1);
    let q = vec2<u32>(clamp(xy, vec2<i32>(0), last));
    return bitcast<f32>(src[q.y * P.width + q.x]);
}

fn rounded_product(a: f32, b: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a * b) | P.op);
}

fn gain_channel(x: u32, y: u32, channel: u32) -> u32 {
    let offset = 3u * x;
    let sample = src_pixel(y, offset + channel);
    if (sample == 255u && src_pixel(y, offset) == 255u &&
        src_pixel(y, offset + 1u) == 255u && src_pixel(y, offset + 2u) == 255u) {
        return 255u;
    }
    let base = P.off_y + y * P.ksize_x * 3u + channel;
    let left = u32(bitcast<f32>(table[offset]));
    let right = min(left + 1u, P.ksize_x - 1u);
    let a = bitcast<f32>(table[base + left * 3u]);
    let b = bitcast<f32>(table[base + right * 3u]);
    let wa = bitcast<f32>(table[offset + 1u]);
    let wb = bitcast<f32>(table[offset + 2u]);
    let weight = rounded_product(a, wa) + rounded_product(b, wb);
    let v = f32(sample);
    let lift = min(rounded_product(max(weight - 1., 0.), v),
                   rounded_product(bitcast<f32>(P.level), 255. - v));
    let value = rounded_product(v, min(weight, 1.)) + lift;
    let lower = u32(value);
    let part = value - f32(lower);
    return lower + select(0u, 1u, part > .5 || (part == .5 && (lower & 1u) != 0u));
}

@compute @workgroup_size(128)
fn apply_gain(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words) { return; }
    var packed = 0u;
    for (var j = 0u; j < 4u; j++) {
        let i = min(id.x * 4u + j, P.width * 3u - 1u);
        packed |= gain_channel(i / 3u, id.y, i % 3u) << (8u * j);
    }
    dst[id.y * P.words + id.x] = packed;
}

fn ridge(xy: vec2<i32>, delta: vec2<i32>, centre: f32, threshold: f32) -> bool {
    let a = sample_float(xy - delta);
    let b = sample_float(xy + delta);
    let l = sample_float(xy - 2 * delta);
    let r = sample_float(xy + 2 * delta);
    return centre >= a && centre >= b && centre - (l + r) * 0.5 > threshold;
}

@compute @workgroup_size(128)
fn ridge_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words) {
        return;
    }
    let threshold = bitcast<f32>(P.op);
    var word = 0u;
    for (var i = 0u; i < 4u; i++) {
        let index = id.x * 4u + i;
        let xy = vec2<i32>(i32(index % P.width), i32(P.off_y + index / P.width));
        let c = sample_float(xy);
        if (ridge(xy, vec2<i32>(1, 0), c, threshold) ||
            ridge(xy, vec2<i32>(0, 1), c, threshold) ||
            ridge(xy, vec2<i32>(1, 1), c, threshold) ||
            ridge(xy, vec2<i32>(-1, 1), c, threshold)) {
            word |= 1u << (8u * i);
        }
    }
    dst[id.x] = word;
}

fn line_round(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) | P.op);
}

@compute @workgroup_size(128)
fn line_bounds(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.width) {
        return;
    }
    let space = min(id.xy, vec2<u32>(P.width, P.height) - id.xy - vec2<u32>(1u));
    let direct = min(space.x, space.y) >= P.ksize_x;
    var result = vec2<f32>(-100.0);
    var at = 4u;
    for (var k = 0u; k < 8u; k++) {
        let count = table[at];
        let weight = bitcast<f32>(table[at + 1u]);
        at += 2u;
        var sum = 0.0;
        var err = 0.0;
        for (var q = 0u; q < count; q++) {
            var x = i32(id.x) + bitcast<i32>(table[at]);
            var y = i32(id.y) + bitcast<i32>(table[at + 1u]);
            at += 2u;
            if (!direct) {
                x = border_index(x, i32(P.width));
                y = border_index(y, i32(P.height));
            }
            let v = bitcast<f32>(src[u32(y) * P.width + u32(x)]);
            let next = line_round(sum + v);
            let part = line_round(next - sum);
            err += line_round(sum - line_round(next - part)) + line_round(v - part);
            sum = next;
        }
        let a = line_round(sum * weight);
        let b = line_round(fma(err, weight, line_round(fma(sum, weight, -a))));
        let c = line_round(a + b);
        let tail = line_round(line_round(a - c) + b);
        let bound = 2.0e-11;
        let low = line_round(c + line_round(tail - bound));
        let high = line_round(c + line_round(tail + bound));
        result = max(result, vec2<f32>(low, high));
    }
    let index = 2u * (id.y * P.width + id.x);
    dst[index] = bitcast<u32>(result.x);
    dst[index + 1u] = bitcast<u32>(result.y);
}

fn line_interval(xy: vec2<i32>) -> vec2<f32> {
    let last = vec2<i32>(i32(P.width) - 1, i32(P.height) - 1);
    let q = vec2<u32>(clamp(xy, vec2<i32>(0), last));
    let i = 2u * (q.y * P.width + q.x);
    return vec2<f32>(bitcast<f32>(src[i]), bitcast<f32>(src[i + 1u]));
}

fn line_score(xy: vec2<i32>, dir: vec2<i32>, c: vec2<f32>) -> vec2<f32> {
    let a = max(line_interval(xy + dir), line_interval(xy - dir));
    let b = line_interval(xy + 2 * dir) + line_interval(xy - 2 * dir);
    return select(vec2<f32>(-100.0), c - b.yx * 0.5, c >= a.yx);
}

fn line_flags(xy: vec2<i32>) -> u32 {
    let c = line_interval(xy);
    let floors = vec2<f32>(bitcast<f32>(table[1]), bitcast<f32>(table[3]));
    if (c.y <= min(floors.x, floors.y)) {
        return 0u;
    }
    let a = max(line_score(xy, vec2<i32>(0, 1), c), line_score(xy, vec2<i32>(1, 0), c));
    let b = max(line_score(xy, vec2<i32>(1, 1), c), line_score(xy, vec2<i32>(1, -1), c));
    let peak = max(a, b);
    let direct = (peak > vec2<f32>(bitcast<f32>(table[0]))) & (c > vec2<f32>(floors.x));
    let bridge = (peak > vec2<f32>(bitcast<f32>(table[2]))) & (c > vec2<f32>(floors.y));
    return u32(direct.x) + 2u * u32(bridge.x) + 4u * u32(direct.x != direct.y || bridge.x != bridge.y);
}

@compute @workgroup_size(128)
fn line_ridges(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words) {
        return;
    }
    var value = 0u;
    for (var i = 0u; i < 4u; i++) {
        let xy = vec2<i32>(i32(id.x * 4u + i), i32(P.off_y + id.y));
        value |= line_flags(xy) << (8u * i);
    }
    dst[id.y * P.words + id.x] = value;
}

@compute @workgroup_size(128)
fn binary_runs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let down = P.op == 1u;
    let length = select(P.width, P.height, down);
    let start = 512u * group.x;
    let r = P.ksize_x;
    let s = P.ksize_y;
    let halo = 2u * (r + s);
    let base = start - halo;
    for (var i = lane; i < 512u + 2u * halo; i += 128u) {
        let index = base + i;
        var sample = 0u;
        if (index < length) {
            if (!down) {
                sample = src_pixel(group.y, index);
            } else if (P.width % 4u == 0u) {
                sample = src[index * P.words + group.y];
            } else {
                let col = 4u * group.y;
                for (var c = 0u; c < 4u; c++) {
                    if (col + c < P.width) {
                        sample |= src_pixel(index, col + c) << (8u * c);
                    }
                }
            }
        }
        line[i] = sample;
    }
    workgroupBarrier();
    for (var i = lane + r; i < 512u + 2u * halo - r; i += 128u) {
        var value = 0u;
        for (var j = i - r; j <= i + r; j++) {
            value |= line[j];
        }
        line[1024u + i] = select(0xffffffffu, value, base + i < length);
    }
    workgroupBarrier();
    for (var i = lane + halo - s; i < 512u + halo + s; i += 128u) {
        var value = 0xffffffffu;
        for (var j = i - (r + s); j <= i + r + s; j++) {
            value &= line[1024u + j];
        }
        line[i] = select(0u, value, base + i < length);
    }
    workgroupBarrier();
    for (var i = lane; i < 512u; i += 128u) {
        var value = 0u;
        for (var j = i + halo - s; j <= i + halo + s; j++) {
            value |= line[j];
        }
        line[1024u + i] = value;
    }
    workgroupBarrier();
    if (down) {
        for (var i = lane; i < 512u; i += 128u) {
            if (start + i < length) {
                let index = (start + i) * P.words + group.y;
                dst[index] = work[index] | line[1024u + i];
            }
        }
    } else if (start + lane * 4u < length) {
        let j = 1024u + 4u * lane;
        let value = line[j] | (line[j + 1u] << 8u) | (line[j + 2u] << 16u) | (line[j + 3u] << 24u);
        dst[group.y * P.words + start / 4u + lane] = value;
    }
}

fn area_sum(offset: u32, top: u32, bottom: u32, last: bool, floating: bool) -> f32 {
    let x = offset / P.ksize_x;
    let left = table[x];
    let right = table[x + 1u];
    let column = table[left] * P.ksize_x + offset % P.ksize_x;
    var y = table[top] - P.anchor_y;
    var sum = 0.;
    for (var r = top + 1u; r < bottom; r++) {
        var i = column;
        var row = 0.;
        for (var t = left + 1u; t < right; t++) {
            var value: f32;
            if (floating) {
                value = bitcast<f32>(src[y * P.in_step + i]);
            } else {
                value = f32(src_pixel(y, i));
            }
            row = fma(value, bitcast<f32>(table[t]), row);
            i += P.ksize_x;
        }
        let weight = bitcast<f32>(table[r]);
        if (last) {
            sum = fma(row, weight, sum);
        } else {
            sum = line_round(sum + line_round(row * weight));
        }
        y++;
    }
    return sum;
}

@compute @workgroup_size(32, 2)
fn sample_area(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words || id.y >= P.height) {
        return;
    }
    let y_index = P.width + 1u + P.off_y + id.y;
    let top = table[y_index];
    let bottom = table[y_index + 1u];
    if (P.level != 0u) {
        let tail = (id.x >> 2u) == ((P.words - 1u) >> 2u);
        let value = area_sum(id.x, top, bottom, tail, true);
        dst[id.y * P.words + id.x] = bitcast<u32>(value);
        return;
    }
    var packed = 0u;
    for (var k = 0u; k < 4u; k++) {
        let offset = id.x * 4u + k;
        let x = offset / P.ksize_x;
        if (x >= P.width) {
            break;
        }
        let sum = area_sum(offset, top, bottom, id.x + 1u == P.words, false);
        packed |= u32(round(clamp(sum, 0., 255.))) << (8u * k);
    }
    dst[id.y * P.words + id.x] = packed;
}

@compute @workgroup_size(128)
fn quantize(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words) {
        return;
    }
    var packed = 0u;
    for (var k = 0u; k < 4u; k++) {
        let index = id.x * 4u + k;
        if (index >= P.width) {
            break;
        }
        let value = bitcast<f32>(src[index]);
        var level = 0u;
        for (var step = 128u; step > 0u; step >>= 1u) {
            let cut = bitcast<f32>(table[level + step - 1u]);
            level += select(0u, step, value >= cut);
        }
        packed |= level << (k * 8u);
    }
    dst[id.x] = packed;
}

var<workgroup> m_count: array<atomic<u32>, 513>;
var<workgroup> m_totals: array<u32, 512>;

@compute @workgroup_size(256)
fn gather_bins(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let shift = P.ksize_x;
    let channel = group.y;
    let state = channel * 6u;
    let high = 0xffffff00u << shift;
    let a = select(dst[state], 0u, shift == 24u);
    let b = select(dst[state + 1u], 0u, shift == 24u);
    let begin = group.x * 4096u;
    for (var i = begin + lane; i < min(begin + 4096u, P.width); i += 256u) {
        if (((table[i >> 2u] >> (8u * (i & 3u))) & 255u) == 0u) {
            continue;
        }
        let raw = src[i * P.ksize_y + channel];
        if ((raw & 0x7f800000u) == 0x7f800000u) {
            atomicStore(&m_count[512u], 1u);
        }
        let key = raw ^ select(0x80000000u, 0xffffffffu, (raw & 0x80000000u) != 0u);
        let bin = (key >> shift) & 255u;
        if ((key & high) == a) {
            atomicAdd(&m_count[bin], 1u);
        } else if ((key & high) == b) {
            atomicAdd(&m_count[bin + 256u], 1u);
        }
    }
    workgroupBarrier();
    let start = (P.anchor_x * channel + P.border + group.x) * 513u;
    work[start + lane] = atomicLoad(&m_count[lane]);
    if (a != b) {
        work[start + lane + 256u] = atomicLoad(&m_count[lane + 256u]);
    }
    if (lane == 0u) {
        work[start + 512u] = atomicLoad(&m_count[512u]);
    }
}

@compute @workgroup_size(256)
fn choose_bins(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let shift = P.ksize_x;
    let channel = group.y;
    let state = channel * 6u;
    let a = select(dst[state], 0u, shift == 24u);
    let b = select(dst[state + 1u], 0u, shift == 24u);
    let start = P.anchor_x * channel * 513u;
    var ct = 0u;
    var other = 0u;
    for (var i = 0u; i < P.anchor_x; i++) {
        ct += work[start + 513u * i + lane];
        if (a != b) {
            other += work[start + 513u * i + lane + 256u];
        }
    }
    m_totals[lane] = ct;
    m_totals[lane + 256u] = select(other, ct, a == b);
    if (shift == 24u) {
        for (var i = lane; i < P.anchor_x; i += 256u) {
            if (work[start + 513u * i + 512u] != 0u) {
                atomicStore(&m_count[0u], 1u);
            }
        }
    }
    workgroupBarrier();
    storageBarrier();
    if (lane == 0u) {
        var left = dst[state + 2u];
        var right = dst[state + 3u];
        if (shift == 24u) {
            var total = 0u;
            for (var j = 0u; j < 256u; j++) {
                total += m_totals[j];
            }
            left = select(P.off_x, (max(1u, total) - 1u) / 2u, P.off_x == 0xffffffffu);
            right = select(P.off_y, total / 2u, P.off_y == 0xffffffffu);
            dst[state + 4u] = total;
            dst[state + 5u] = atomicLoad(&m_count[0u]);
        }
        for (var j = 0u; j < 256u; j++) {
            if (left < m_totals[j]) {
                dst[state] = a | (j << shift);
                dst[state + 2u] = left;
                break;
            }
            left -= m_totals[j];
        }
        for (var j = 0u; j < 256u; j++) {
            if (right < m_totals[j + 256u]) {
                dst[state + 1u] = b | (j << shift);
                dst[state + 3u] = right;
                break;
            }
            right -= m_totals[j + 256u];
        }
    }
}

@compute @workgroup_size(256)
fn decode_bgr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < P.width) {
        let i = gid.x * 3u;
        dst[i] = table[src_pixel(0u, i + 2u)];
        dst[i + 1u] = table[src_pixel(0u, i + 1u)];
        dst[i + 2u] = table[src_pixel(0u, i)];
    }
}

fn contour_pixel(index: u32) -> u32 {
    let n = P.width * P.height;
    if (index >= n) {
        return 0u;
    }
    var base = 0.0;
    var near = false;
    if (P.level == 0u) {
        base = bitcast<f32>(work[index]);
        near = work[n + index] != 0u;
    } else {
        let col = i32(index % P.width);
        let row = i32(index / P.width + P.off_y);
        let radius = i32(P.level);
        let r = max(radius, 2);
        for (var j = -r; j <= r; j++) {
            let v = u32(border_index(row+j, i32(P.in_step))) * P.width;
            var sum = 0.0;
            for (var i = -r; i <= r; i++) {
                let k = v + u32(border_index(col+i, i32(P.width)));
                let black = ((work[k>>2u] >> ((k & 3u)*8u)) & 255u) != 0u;
                if (black) {
                    near = near || (abs(i) <= radius && abs(j) <= radius);
                    if (abs(i) <= 2) {
                        sum += bitcast<f32>(table[20480u + P.width + P.height + u32(i+2)]);
                    }
                }
            }
            if (abs(j) <= 2) {
                base += sum * bitcast<f32>(table[20480u + P.width + P.height + u32(j+2)]);
            }
        }
        if (P.op == 0u && abs(base - 0.85) <= 0.000004) {
            return 2u;
        }
    }
    let force = P.op == 0u && base >= 0.85;
    if (!near && !force) {
        return 0u;
    }
    let x = bitcast<i32>(table[20480u + index % P.width]);
    let y = bitcast<i32>(table[20480u + P.width + index / P.width]);
    let code = u32((y & 31) * 32 + (x & 31)) * 20u;
    let cols = P.ksize_x;
    let rows = P.ksize_y;
    let size = cols * rows;
    var contrast = 0.0;
    var scale = 0.0;
    var wt = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let v = u32(clamp((y >> 5u) + i32(j) - 1, 0, i32(rows) - 1));
        for (var i = 0u; i < 4u; i++) {
            let u = u32(clamp((x >> 5u) + i32(i) - 1, 0, i32(cols) - 1));
            let k = v * cols + u;
            let p = bitcast<f32>(src[k]) * bitcast<f32>(table[code + 4u*j + i]);
            contrast += p;
            scale += abs(p);
            if ((j == 1u || j == 2u) && (i == 1u || i == 2u)) {
                wt += bitcast<f32>(src[size+k]) * bitcast<f32>(table[code + 16u + 2u * (j-1u) + i - 1u]);
            }
        }
    }
    let delta = clamp(contrast / 77.0, -0.60, 0.60);
    let mixed = (base - 0.5) * (1.0 - wt) + wt * delta + bitcast<f32>(P.off_x);
    let uncertainty = 0.000005 * (1.0 + scale / 77.0);
    if ((near && abs(mixed) <= uncertainty) || (force && abs(contrast) <= 0.000005 * (1.0 + scale))) {
        return 2u;
    }
    return select(0u, 1u, (near && mixed > 0.0) || (force && contrast > 0.0));
}

@compute @workgroup_size(128)
fn print_contours(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.words) {
        let i = id.x * 4u;
        dst[id.x] = contour_pixel(i) | (contour_pixel(i+1u)<<8u) |
                    (contour_pixel(i+2u)<<16u) | (contour_pixel(i+3u)<<24u);
    }
}

var<workgroup> invalid_tone: atomic<u32>;

@compute @workgroup_size(128)
fn finish_light(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    var packed = 0u;
    for (var k = 0u; k < 4u; k++) {
        let index = id.x * 4u + k;
        if (index >= P.width) {
            break;
        }
        let channel = index % 3u;
        let weight = work[index / 3u];
        let x = src[index];
        let corrected = bitcast<f32>(x) * bitcast<f32>(weight);
        let value = corrected * bitcast<f32>(table[255u + channel]);
        if (((x & 0x7f800000u) == 0x7f800000u) ||
            ((weight & 0x7f800000u) == 0x7f800000u) ||
            ((bitcast<u32>(corrected) & 0x7f800000u) == 0x7f800000u) ||
            ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u)) {
            atomicStore(&invalid_tone, 1u);
        }
        var level = 0u;
        for (var step = 128u; step > 0u; step >>= 1u) {
            let cut = bitcast<f32>(table[level + step - 1u]);
            level += select(0u, step, value >= cut);
        }
        packed |= level << (k * 8u);
    }
    if (id.x < P.words) {
        dst[id.x] = packed;
    }
    workgroupBarrier();
    if (lid == 0u) {
        dst[P.words + id.x / 128u] = atomicLoad(&invalid_tone);
    }
}

@group(0) @binding(3) var<storage, read_write> parents: array<atomic<u32>>;

fn mask_bit(x: u32, y: u32) -> u32 {
    if (x >= P.width || y >= P.height) {
        return 0u;
    }
    let i = y * P.width + x;
    return select(0u, 1u, (src[i / 4u] & (255u << ((i & 3u) * 8u))) != 0u);
}

@compute @workgroup_size(256)
fn init_labels(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= P.words) {
        return;
    }
    let x = (i % P.in_step) * 2u;
    let y = (i / P.in_step) * 2u;
    dst[i] = mask_bit(x, y) | (mask_bit(x + 1u, y) << 1u) |
             (mask_bit(x, y + 1u) << 2u) | (mask_bit(x + 1u, y + 1u) << 3u);
    atomicStore(&parents[i], i);
    if (i == 0u) {
        atomicStore(&parents[P.words], 0u);
    }
}

fn link_labels(a: u32, b: u32) -> bool {
    var u = a;
    var v = b;
    for (var j = 0u; j < 96u; j++) {
        if (u == v) {
            return true;
        }
        let high = max(u, v);
        let low = min(u, v);
        let ancestor = atomicLoad(&parents[high]);
        if (ancestor == high) {
            let prior = atomicMin(&parents[high], low);
            if (prior == high) {
                return true;
            }
            u = prior;
        } else {
            u = atomicLoad(&parents[ancestor]);
            if (u != ancestor) {
                atomicMin(&parents[high], u);
            }
        }
        v = atomicLoad(&parents[low]);
    }
    return false;
}

@compute @workgroup_size(256)
fn join_labels(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= P.words) {
        return;
    }
    let a = dst[i];
    if (a == 0u) {
        return;
    }
    let s = P.in_step;
    let x = i % s;
    var ok = true;
    if (i >= s) {
        if (x > 0u && (a & 1u) != 0u && (dst[i - s - 1u] & 8u) != 0u) {
            ok = link_labels(i, i - s - 1u) && ok;
        }
        if ((a & 3u) != 0u && (dst[i - s] & 12u) != 0u) {
            ok = link_labels(i, i - s) && ok;
        }
        if (x + 1u < s && (a & 2u) != 0u && (dst[i - s + 1u] & 4u) != 0u) {
            ok = link_labels(i, i - s + 1u) && ok;
        }
    }
    if (x > 0u && (a & 5u) != 0u && (dst[i - 1u] & 10u) != 0u) {
        ok = link_labels(i, i - 1u) && ok;
    }
    if (!ok) {
        atomicStore(&parents[P.words], 1u);
    }
}

@compute @workgroup_size(256)
fn read_labels(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= P.words) {
        return;
    }
    if (i == 0u && atomicLoad(&parents[P.words]) != 0u) {
        dst[i] = 0xffffffffu;
        return;
    }
    if (dst[i] == 0u) {
        return;
    }
    var j = i;
    for (var step = 0u; step < 96u; step++) {
        let k = atomicLoad(&parents[j]);
        if (k == j) {
            dst[i] |= k << 4u;
            atomicStore(&parents[i], k);
            return;
        }
        j = k;
    }
    dst[i] = 0xffffffffu;
}

@compute @workgroup_size(128)
fn glare_sample(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = id.x;
    if (n >= P.words) {
        return;
    }
    let pos = dst[n];
    let x = i32(pos % P.width);
    let y = i32(pos / P.width);
    var total = 0u;
    var grain = 0u;
    var count = 0u;
    for (var j = -5; j <= 5; j++) {
        let row = u32(border_index(y + j, i32(P.height))) * P.width;
        for (var k = -5; k <= 5; k++) {
            let i = row + u32(border_index(x + k, i32(P.width)));
            let shift = (i & 3u) * 8u;
            if (((src[i >> 2u] >> shift) & 255u) >= 245u) {
                count++;
                total += (table[i >> 2u] >> shift) & 255u;
                grain += min(18u, (work[i >> 2u] >> shift) & 255u);
            }
        }
    }
    dst[n] = count;
    dst[n + P.words] = total | (grain << 16u);
}

@compute @workgroup_size(128)
fn pack_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words) {
        return;
    }
    let word = id.x - P.anchor_x;
    let x = word * 32u;
    var flags = 0u;
    var value = 0u;
    if (x < P.width) {
        if (P.level == 0u) {
            for (var j = 0u; j < 8u; j++) {
                let pos = x + j * 4u;
                let offset = id.y * P.in_step + pos;
                let shift = (offset & 3u) * 8u;
                var v = 0u;
                if (pos < P.width) {
                    v = src[offset >> 2u] >> shift;
                    if (shift != 0u && ((offset >> 2u) + 1u) * 4u < P.in_step * P.height) {
                        v |= src[(offset >> 2u) + 1u] << (32u - shift);
                    }
                }
                if (pos + 4u > P.width && pos < P.width) {
                    v &= (1u << (8u * (P.width - pos))) - 1u;
                }
                let bits = v & 0x01010101u;
                flags |= u32(v != bits * 255u) | (u32(v != bits) << 1u);
                value |= ((bits * 0x01020408u) >> 24u) << (4u * j);
            }
        } else {
            value = src[id.y * P.ksize_x + word];
        }
        value ^= P.op;
        if (x + 32u > P.width) {
            value &= (1u << (P.width - x)) - 1u;
        }
    }
    if (flags != 0u) {
        atomicOr(&parents[id.y], flags);
    }
    dst[id.y * P.words + id.x] = value;
}

@compute @workgroup_size(128)
fn grow_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words) {
        return;
    }
    let step = 1u << P.level;
    let shift = step & 31u;
    let plane = P.words * P.height;
    let src_index = P.level * plane + id.y * P.words + id.x;
    let add = step >> 5u;
    var value = work[src_index];
    if (id.x + add < P.words) {
        value |= work[src_index + add] >> shift;
        if (shift != 0u && id.x + add + 1u < P.words) {
            value |= work[src_index + add + 1u] << (32u - shift);
        }
    }
    work[src_index + plane] = value;
}

fn mask_run(base: u32, pos: u32) -> u32 {
    let i = base + (pos >> 5u);
    let shift = pos & 31u;
    let hi = work[i + 1u];
    return (work[i] >> shift) | select(0u, hi << (32u - shift), shift != 0u);
}

@compute @workgroup_size(128)
fn apply_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.ksize_x) {
        return;
    }
    var value = 0u;
    for (var i = 0u; i < 4u * P.runs; i += 4u) {
        let y = id.y + table[i];
        if (y < P.height) {
            let base = y * P.words + id.x + table[i + 3u];
            value |= mask_run(base, table[i + 1u]) | mask_run(base, table[i + 2u]);
        }
    }
    dst[id.y * P.ksize_x + id.x] = value ^ P.op;
}

@compute @workgroup_size(128)
fn mask_range(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.height) {
        atomicOr(&parents[P.height], atomicLoad(&parents[id.x]));
    }
}

@compute @workgroup_size(128)
fn unpack_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.off_x) {
        let value = src[id.y * P.ksize_x + (id.x >> 3u)] >> (4u * (id.x & 7u));
        let result = ((value & 15u) * 0x00204081u) & 0x01010101u;
        let flags = atomicLoad(&parents[P.height]);
        dst[id.y * P.off_x + id.x] = result * select(1u, 255u, flags == 2u);
        if (id.x == 0u && id.y == 0u) {
            dst[P.height * P.off_x] = flags;
        }
    }
}

var<workgroup> samples: array<u32,128>;
@compute @workgroup_size(64)
fn row_medians(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) i: u32){
    let begin = group.y * P.width + group.x * P.in_step;
    let n = P.ksize_x;
    for (var j = i; j < 128u; j += 64u){
        var value = 0xffffffffu;
        if (j < n) {value = src[begin+j] & 0x7fffffffu;}
        samples[j] = value;
    }
    workgroupBarrier();
    for(var size = 2u; size <= 128u; size *= 2u){
        for(var pitch = size >> 1u; pitch > 0u; pitch >>= 1u){
            let lo = i + (i & ~(pitch - 1u));
            let hi = lo + pitch;
            let a = samples[lo];
            let b = samples[hi];
            let swap = (a > b) != ((lo & size) != 0u);
            samples[lo] = select(a,b,swap);
            samples[hi] = select(b,a,swap);
            workgroupBarrier();
        }
    }
    if (i == 0u) {
        let index = 2u * (group.x * P.height + group.y);
        dst[index] = samples[(n - 1u) / 2u];
        dst[index + 1u] = samples[n / 2u];
    }
}

fn plate_weights(x: u32) -> vec4<f32> {
    let w = vec4<f32>(-27.0, 225.0, 67.0, -9.0) / 256.0;
    return select(w.wzyx, w, (x & 1u) != 0u);
}

fn plate_pick(index: u32) -> u32 {
    let x = index % P.width;
    let y = index / P.width + P.off_y;
    let left = i32((x + 1u) / 2u) - 2;
    let top = i32((y + 1u) / 2u) - 2;
    let wx = plate_weights(x);
    let wy = plate_weights(y);
    let w = P.width / 2u;
    var label = 0u;
    var best = 1.e20;
    var next = 1.e20;
    var max_error = 0.0;
    for (var k = 0u; k < P.level; k++) {
        var cost = 0.0;
        var scale = 0.0;
        for (var j = 0u; j < 4u; j++) {
            let row = u32(clamp(top + i32(j), 0, i32(P.in_step)-1));
            let start = (k * P.in_step + row) * w;
            var sum = 0.0;
            var magnitude = 0.0;
            for (var i = 0u; i < 4u; i++) {
                let col = u32(clamp(left + i32(i), 0, i32(w)-1));
                let v = bitcast<f32>(src[start + col]) * wx[i];
                sum += v;
                magnitude += abs(v);
            }
            cost += sum * wy[j];
            scale += magnitude * abs(wy[j]);
        }
        max_error = max(max_error, scale);
        if (cost < best) {
            next = best;
            best = cost;
            label = k;
        } else {
            next = min(next, cost);
        }
    }
    return select(label, 255u, next - best <= 0.000004 * (1.0 + max_error));
}

@compute @workgroup_size(128)
fn pick_plate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.words) { return; }
    let i = id.x * 4u;
    dst[id.x] = plate_pick(i) | (plate_pick(i+1u)<<8u) | (plate_pick(i+2u)<<16u) | (plate_pick(i+3u)<<24u);
}

var<workgroup> bg_peak: atomic<u32>;
var<workgroup> bg_gradient: atomic<u32>;
var<workgroup> bg_near: atomic<u32>;

fn maximum_feature(k: u32, v: vec3<u32>) {
    atomicMax(&parents[k], v.x);
    atomicMax(&parents[k+P.runs], v.y);
    atomicOr(&parents[k+2u*P.runs], v.z);
}

@compute @workgroup_size(128)
fn component_peaks(@builtin(workgroup_id) block: vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    var base = vec3<u32>(0u);
    var previous = 0u;
    var peak = vec3<u32>(0u);
    for (var j = 0u; j < 8u; j++) {
        let index = block.x * 1024u + lane + j * 128u;
        if (index >= P.words) {break;}
        let v = vec2<u32>(src[index], src[P.words+index]);
        let key = table[index];
        if (key >= P.runs || any((v & vec2<u32>(0x7fffffffu)) >= vec2<u32>(0x7f800000u)) || any(v == vec2<u32>(0x80000000u))) {
            atomicStore(&parents[P.runs*3u], 1u);
            break;
        }
        let encoded = select(v ^ vec2<u32>(0x80000000u), ~v, v >= vec2<u32>(0x80000000u));
        let shift = (index & 3u)*8u;
        let k = index >> 2u;
        var flags = select(0u, 1u,((dst[k]>>shift)&255u)!=0u);
        if (P.op != 0u && ((dst[k + (P.words + 3u) / 4u]>>shift)&255u)!=0u) { flags |= 2u; }
        if (key == 0u) {
            base = vec3<u32>(max(base.xy, encoded), base.z|flags);
        } else {
            if (key != previous && previous != 0u) {
                maximum_feature(previous, peak);
                peak = vec3<u32>(0u);
            }
            previous = key;
            peak = vec3<u32>(max(peak.xy, encoded), peak.z|flags);
        }
    }
    if (previous != 0u) {maximum_feature(previous, peak);}
    atomicMax(&bg_peak, base.x);
    atomicMax(&bg_gradient, base.y);
    atomicOr(&bg_near, base.z);
    workgroupBarrier();
    if (lane == 0u) {maximum_feature(0u, vec3<u32>(atomicLoad(&bg_peak), atomicLoad(&bg_gradient), atomicLoad(&bg_near)));}
}

fn gate_pixel(index: u32) -> u32 {
    if (index >= P.words) { return 0u; }
    let d = bitcast<f32>(src[index]);
    let cutoff = bitcast<f32>(P.border);
    if (d <= cutoff) { return 0u; }
    let x = i32(index % P.width);
    let y = i32(index / P.width);
    let r = i32(P.ksize_x);
    var peak = d;
    var mask = P.op;
    for (var j = -r; j <= r; j++) {
        for (var i = -r; i <= r; i++) {
            if ((mask & 1u) != 0u && x+i >= 0 && x+i < i32(P.width) && y+j >= 0 && y+j < i32(P.height)) {
                let n = u32(y+j) * P.width + u32(x+i);
                if ((src[n] & 0x7fffffffu) >= 0x7f800000u) { return 3u; }
                peak = max(peak, bitcast<f32>(src[n]));
            }
            mask >>= 1u;
        }
    }
    let level = bitcast<f32>(table[index]);
    if (!(level > 1.e-7) || table[index] >= 0x7f800000u) { return 3u; }
    let ratio = clamp(peak / level, 0.0, 1.5);
    let t = peak * exp(-bitcast<f32>(P.level) * (ratio * ratio));
    if (abs(d-t) <= 0.000012 * max(1.0, abs(peak))) { return 2u; }
    return select(0u, 1u, d > t);
}

@compute @workgroup_size(128)
fn ink_gate(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x * 4u;
    if (k >= P.words) { return; }
    let region = work[id.x];
    var out = 0u;
    for (var j = 0u; j < 4u; j++) {
        let shift = j * 8u;
        if (((region >> shift) & 255u) != 0u) {
            out |= gate_pixel(k+j) << shift;
        }
    }
    dst[id.x] = out;
}

fn reflect_at(p: i32, n: i32, delta: i32) -> u32 {
    if (p >= 0 && p < n) {
        return u32(p);
    }
    if (n <= 1) {
        return 0u;
    }
    var q = p;
    loop {
        if (q < 0) {
            q = -q - 1 + delta;
        } else {
            q = n - 1 - (q - n) - delta;
        }
        if (q >= 0 && q < n) {
            break;
        }
    }
    return u32(q);
}

@compute @workgroup_size(64)
fn staff_profiles(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(local_invocation_index) local: u32) {
    let col_idx = group.y / P.runs;
    let slope_idx = group.y % P.runs;
    let center_x = i32(table[col_idx]);
    let slope = bitcast<f32>(table[P.words + slope_idx]);
    let half_w = i32(P.ksize_x);
    let width = 2 * half_w + 1;
    let inv_w = bitcast<f32>(P.pad0);
    let y_start = i32(group.x * 64u) - 1;
    let h = i32(P.height);
    let w = i32(P.width);
    for (var i = local; i < 66u; i += 64u) {
        let y = i32(reflect_at(y_start + i32(i), h, 1));
        var sum = 0.0;
        for (var j = 0; j < width; j++) {
            let dx = f32(j - half_w);
            let col = reflect_at(center_x + j - half_w, w, 0);
            let v = fma(slope, dx, f32(y));
            let top = i32(floor(v));
            let inside = top >= 0 && top + 1 < h;
            let r0 = select(reflect_at(top, h, 0), u32(top), inside);
            let r1 = select(reflect_at(top + 1, h, 0), u32(top + 1), inside);
            let a = bitcast<f32>(src[r0 * P.width + col]);
            let b = bitcast<f32>(src[r1 * P.width + col]);
            sum += fma(v - f32(top), b - a, a);
        }
        line[i] = bitcast<u32>(sum * inv_w);
    }
    workgroupBarrier();
    let out_y = group.x * 64u + local;
    if (out_y < P.height) {
        let w0 = bitcast<f32>(P.off_x);
        let w1 = bitcast<f32>(P.off_y);
        let above = bitcast<f32>(line[local]);
        let mid = bitcast<f32>(line[local + 1u]);
        let below = bitcast<f32>(line[local + 2u]);
        let blurred = fma(above + below, w1, mid * w0);
        dst[group.y * P.height + out_y] = bitcast<u32>(blurred);
    }
}

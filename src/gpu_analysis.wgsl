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
    let start = group.x * TILE;
    let first = i32(start) - i32(P.anchor_x);
    let offset = (group.y / P.in_step) * P.words + group.y % P.in_step;
    for (var i = local; i < TILE + P.ksize_x - 1u; i += 64u) {
        let at = u32(border_index(first + i32(i), i32(length)));
        if (columns) {
            line[i] = work[group.y * P.height + at];
        } else {
            line[i] = src[offset + at * P.in_step];
        }
    }
    workgroupBarrier();
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < P.ksize_x; k++) {
        let i = k + local;
        let values = vec4<u32>(line[i], line[i + 64u], line[i + 128u], line[i + 192u]);
        sum = fma(bitcast<vec4<f32>>(values), vec4<f32>(bitcast<f32>(table[k])), sum);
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

@compute @workgroup_size(64)
fn float_columns(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_index) local: u32) {
    float_pass(group, local, true);
}

@compute @workgroup_size(64)
fn blur_rows(@builtin(workgroup_id) group: vec3<u32>,
             @builtin(local_invocation_index) local: u32) {
    let y = group.y;
    let first = i32(group.x * TILE) - i32(P.anchor_x);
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
    for (var c = 0u; c < 4u; c++) {
        let i = local + c * 64u;
        let x = group.x * TILE + i;
        var sum = 0u;
        for (var k = 0u; k < P.ksize_x; k++) {
            sum += table[P.off_x + k] * line[i + k];
        }
        if (x < P.width) {
            work[y * P.words * 4u + x] = sum;
        }
    }
}

@compute @workgroup_size(64)
fn blur_columns(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.x;
    let y = id.y;
    if (word >= P.words || y >= P.height) {
        return;
    }
    var sum = vec4<u32>(0u);
    for (var k = 0u; k < P.ksize_y; k++) {
        let row = border_index(i32(y + k) - i32(P.anchor_y), i32(P.height));
        if (row < 0) {
            continue;
        }
        let at = (u32(row) * P.words + word) * 4u;
        sum += table[P.off_y + k] *
               vec4<u32>(work[at], work[at + 1u], work[at + 2u], work[at + 3u]);
    }
    let out = min((sum + vec4<u32>(32768u)) >> vec4<u32>(16u), vec4<u32>(255u));
    dst[y * P.words + word] = out.x | (out.y << 8u) | (out.z << 16u) | (out.w << 24u);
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

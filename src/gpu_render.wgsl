struct Params {
    out_width: u32, band_rows: u32, row0: u32, turns: u32,
    unrot_w: u32, unrot_h: u32, out_words: u32, out_mode: u32,
    cubic_variant: u32, linear_variant: u32, fused: u32, zero: u32,
    src_w: u32, src_h: u32, src_step: u32, win_row0: u32,
    win_rows: u32, scale: f32, has_mask: u32, test_count: u32,
    mask_w: u32, mask_h: u32, mask_step: u32, outside: u32,
    n_table: u32, grid_n: u32, grid_first: f32, grid_scale: f32,
    series_terms: u32, has_z: u32, has_d: u32, has_keystone: u32,
    z_nx: u32, z_ny: u32, d_nx: u32, d_ny: u32,
    tps_count: u32, pad1: u32, pad2: u32, pad3: u32,
    off_s: u32, off_u: u32, off_grid: u32, off_z: u32,
    off_dx: u32, off_dy: u32, off_sites: u32, off_weights: u32,
    off_colx: u32, off_rowy: u32, off_cubic: u32, off_linear: u32,
    off_test: u32, pad4: u32, pad5: u32, pad6: u32,
    consts: array<vec4<f32>, 44>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> tables: array<f32>;
@group(0) @binding(2) var<storage, read> source: array<u32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;
@group(0) @binding(5) var<storage, read_write> status: array<atomic<u32>>;

fn kept(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ P.zero);
}
fn kept3(x: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(x) ^ vec3<u32>(P.zero));
}

alias df = vec2<f32>;

fn two_sum(a: f32, b: f32) -> df {
    let s = kept(a + b);
    let v = kept(s - a);
    return df(s, kept(kept(a - kept(s - v)) + kept(b - v)));
}
fn fast_two_sum(a: f32, b: f32) -> df {
    let s = kept(a + b);
    return df(s, kept(b - kept(s - a)));
}
fn two_prod(a: f32, b: f32) -> df {
    let p = kept(a * b);
    if (P.fused != 0u) {
        return df(p, kept(fma(a, b, -p)));
    }
    let ca = kept(4097.0 * a);
    let ah = kept(ca - kept(ca - a));
    let al = kept(a - ah);
    let cb = kept(4097.0 * b);
    let bh = kept(cb - kept(cb - b));
    let bl = kept(b - bh);
    let e = kept(kept(kept(kept(ah * bh) - p) + kept(ah * bl)) + kept(al * bh));
    return df(p, kept(e + kept(al * bl)));
}
fn df_add(a: df, b: df) -> df {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let u = fast_two_sum(s.x, kept(s.y + t.x));
    return fast_two_sum(u.x, kept(u.y + t.y));
}
fn df_sub(a: df, b: df) -> df {
    return df_add(a, -b);
}
fn df_mul(a: df, b: df) -> df {
    let p = two_prod(a.x, b.x);
    return fast_two_sum(p.x, kept(p.y + kept(kept(a.x * b.y) + kept(a.y * b.x))));
}
fn df_mul_f(a: df, b: f32) -> df {
    let p = two_prod(a.x, b);
    return fast_two_sum(p.x, kept(p.y + kept(a.y * b)));
}
fn df_scaled(a: df, power: f32) -> df {
    return df(kept(a.x * power), kept(a.y * power));
}
fn df_div(a: df, b: df) -> df {
    let q1 = kept(a.x / b.x);
    var r = df_sub(a, df_mul_f(b, q1));
    let q2 = kept(r.x / b.x);
    r = df_sub(r, df_mul_f(b, q2));
    let q3 = kept(r.x / b.x);
    return df_add(fast_two_sum(q1, q2), df(q3, 0.0));
}
fn df_lt(a: df, b: df) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}
fn df_clamp(a: df, low: df, high: df) -> df {
    if (df_lt(a, low)) {
        return low;
    }
    if (df_lt(high, a)) {
        return high;
    }
    return a;
}
fn df_floor(a: df) -> df {
    let f = floor(a.x);
    if (f == a.x) {
        return fast_two_sum(f, floor(a.y));
    }
    return df(f, 0.0);
}
fn df_ldexp(a: df, e: i32) -> df {
    return df(ldexp(a.x, e), ldexp(a.y, e));
}

const LN2 = df(0x1.62e43p-1f, -0x1.05c61p-29f);
const INV_FACT3 = df(0x1.555556p-3f, -0x1.555556p-28f);
const INV_FACT4 = df(0x1.555556p-5f, -0x1.555556p-30f);
const INV_FACT5 = df(0x1.111112p-7f, -0x1.dddddep-32f);
const INV_FACT6 = df(0x1.6c16c2p-10f, -0x1.27d27ep-35f);
const INV_FACT7 = df(0x1.a01a02p-13f, -0x1.7f97fap-39f);
const INV_FACT8 = df(0x1.a01a02p-16f, -0x1.7f97fap-42f);
const INV_FACT9 = df(0x1.71de3ap-19f, 0x1.55b1ccp-45f);
const INV_FACT10 = df(0x1.27e4fcp-22f, -0x1.10ec14p-47f);
const INV_FACT11 = df(0x1.ae6456p-26f, 0x1.fd5138p-52f);
const INV_FACT12 = df(0x1.1eed8ep-29f, 0x1.ff1b12p-54f);
const INV_FACT13 = df(0x1.612462p-33f, -0x1.8af25ep-58f);
const INV_ODD3 = df(0x1.555556p-2f, -0x1.555556p-27f);
const INV_ODD5 = df(0x1.99999ap-3f, -0x1.99999ap-29f);
const INV_ODD7 = df(0x1.24924ap-3f, -0x1.b6db6ep-28f);
const INV_ODD9 = df(0x1.c71c72p-4f, -0x1.c71c72p-31f);
const INV_ODD11 = df(0x1.745d18p-4f, -0x1.745d18p-29f);
const INV_ODD13 = df(0x1.3b13b2p-4f, -0x1.89d89ep-29f);
const INV_ODD15 = df(0x1.111112p-4f, -0x1.dddddep-29f);
const INV_ODD17 = df(0x1.e1e1e2p-5f, -0x1.e1e1e2p-33f);
const INV_ODD19 = df(0x1.af286cp-5f, -0x1.af286cp-32f);

struct ExpParts {
    m: i32,
    s: df,
}
fn df_exp_parts(a: df) -> ExpParts {
    let m = round(a.x * 1.44269504);
    let r = df_sub(a, df_mul_f(LN2, m));
    var p = df_add(INV_FACT12, df_mul(r, INV_FACT13));
    p = df_add(INV_FACT11, df_mul(r, p));
    p = df_add(INV_FACT10, df_mul(r, p));
    p = df_add(INV_FACT9, df_mul(r, p));
    p = df_add(INV_FACT8, df_mul(r, p));
    p = df_add(INV_FACT7, df_mul(r, p));
    p = df_add(INV_FACT6, df_mul(r, p));
    p = df_add(INV_FACT5, df_mul(r, p));
    p = df_add(INV_FACT4, df_mul(r, p));
    p = df_add(INV_FACT3, df_mul(r, p));
    p = df_add(df(0.5, 0.0), df_mul(r, p));
    return ExpParts(i32(m), df_add(r, df_mul(df_mul(r, r), p)));
}
fn df_exp(a: df) -> df {
    let e = df_exp_parts(a);
    return df_ldexp(df_add(df(1.0, 0.0), e.s), e.m);
}
fn df_tanh(a: df) -> df {
    let negative = a.x < 0.0;
    let x = select(a, -a, negative);
    var y = df(1.0, 0.0);
    if (x.x < 20.0) {
        let e = df_exp_parts(df_scaled(x, -2.0));
        var t = e.s;
        if (e.m != 0) {
            t = df_sub(df_ldexp(df_add(df(1.0, 0.0), e.s), e.m), df(1.0, 0.0));
        }
        y = df_div(-t, df_add(df(2.0, 0.0), t));
    }
    return select(y, -y, negative);
}
fn df_log(a: df) -> df {
    var e = i32((bitcast<u32>(a.x) >> 23u) & 255u) - 126;
    var m = df_ldexp(a, -e);
    if (m.x < 0.70710678) {
        m = df_scaled(m, 2.0);
        e -= 1;
    }
    let t = df_div(df_sub(m, df(1.0, 0.0)), df_add(m, df(1.0, 0.0)));
    let t2 = df_mul(t, t);
    var p = df_add(INV_ODD17, df_mul(t2, INV_ODD19));
    p = df_add(INV_ODD15, df_mul(t2, p));
    p = df_add(INV_ODD13, df_mul(t2, p));
    p = df_add(INV_ODD11, df_mul(t2, p));
    p = df_add(INV_ODD9, df_mul(t2, p));
    p = df_add(INV_ODD7, df_mul(t2, p));
    p = df_add(INV_ODD5, df_mul(t2, p));
    p = df_add(INV_ODD3, df_mul(t2, p));
    p = df_add(df(1.0, 0.0), df_mul(t2, p));
    return df_add(df_mul_f(LN2, f32(e)), df_mul(df_scaled(t, 2.0), p));
}

const C_COS_T = 0u;
const C_SIN_T = 1u;
const C_S_FRONT = 2u;
const C_S_BACK = 3u;
const C_U_FRONT = 4u;
const C_U_BACK = 5u;
const C_LEFT_METRIC = 6u;
const C_RIGHT_METRIC = 7u;
const C_EDGE_DL = 8u;
const C_EDGE_SL = 9u;
const C_EDGE_DR = 10u;
const C_EDGE_SR = 11u;
const C_TWIST = 12u;
const C_TAPER = 13u;
const C_CURVATURE = 14u;
const C_SKEW = 15u;
const C_BEND = 16u;
const C_COSH_HALF = 17u;
const C_SINH_HALF = 18u;
const C_K2 = 19u;
const C_K3 = 20u;
const C_COEFFICIENTS = 21u;
const C_EDGES = 29u;
const C_BOUNDS = 37u;
const C_HU_Z = 41u;
const C_HV_Z = 42u;
const C_HU_D = 43u;
const C_HV_D = 44u;
const C_REACH_U = 45u;
const C_REACH_V = 46u;
const C_ROTATION = 47u;
const C_TRANSLATION = 56u;
const C_FOCAL = 59u;
const C_ASPECT = 60u;
const C_CAMERA_SKEW = 61u;
const C_RADIAL = 62u;
const C_PRINCIPAL_X = 63u;
const C_PRINCIPAL_Y = 64u;
const C_NORMALIZER = 65u;
const C_KEYSTONE = 66u;
const C_TPS_CX = 75u;
const C_TPS_CY = 76u;
const C_TPS_SCALE = 77u;
const C_AFFINE_X = 78u;
const C_AFFINE_Y = 81u;
const C_SCALE = 84u;
const C_MIN_DEPTH = 85u;

fn cst(k: u32) -> df {
    let v = P.consts[k >> 1u];
    return select(v.xy, v.zw, (k & 1u) == 1u);
}
fn tab(i: u32) -> df {
    return df(tables[i], tables[i + 1u]);
}

struct Point {
    x: df,
    y: df,
    valid: bool,
}

fn arc_cell(s: df) -> u32 {
    let g = (s.x - P.grid_first) * P.grid_scale;
    var i = 0u;
    if (g >= 0.0 && g < f32(P.grid_n)) {
        i = u32(tables[P.off_grid + u32(g)]);
    }
    for (var step = 0u; step < 64u && i > 0u && df_lt(s, tab(P.off_s + 2u * i)); step++) {
        i -= 1u;
    }
    for (var step = 0u; step < 64u && i + 2u < P.n_table && !df_lt(s, tab(P.off_s + 2u * i + 2u));
         step++) {
        i += 1u;
    }
    return i;
}

fn unarc(s: df) -> df {
    if (df_lt(s, cst(C_S_FRONT))) {
        return df_add(cst(C_U_FRONT), df_div(df_sub(s, cst(C_S_FRONT)), cst(C_LEFT_METRIC)));
    }
    if (df_lt(cst(C_S_BACK), s)) {
        return df_add(cst(C_U_BACK), df_div(df_sub(s, cst(C_S_BACK)), cst(C_RIGHT_METRIC)));
    }
    if (!df_lt(cst(C_S_FRONT), s)) {
        return cst(C_U_FRONT);
    }
    if (!df_lt(s, cst(C_S_BACK))) {
        return cst(C_U_BACK);
    }
    let i = arc_cell(s);
    let s0 = tab(P.off_s + 2u * i);
    let u0 = tab(P.off_u + 2u * i);
    let t = df_div(df_sub(s, s0), df_sub(tab(P.off_s + 2u * i + 2u), s0));
    return df_add(u0, df_mul(t, df_sub(tab(P.off_u + 2u * i + 2u), u0)));
}

fn profile_depth(u: df) -> df {
    if (df_lt(u, df(-0.5, 0.0))) {
        return df_add(cst(C_EDGE_DL), df_mul(cst(C_EDGE_SL), df_tanh(df_add(u, df(0.5, 0.0)))));
    }
    if (df_lt(df(0.5, 0.0), u)) {
        return df_add(cst(C_EDGE_DR), df_mul(cst(C_EDGE_SR), df_tanh(df_sub(u, df(0.5, 0.0)))));
    }
    let q = df_sub(df_mul(u, u), df(0.25, 0.0));
    var bend = df(0.0, 0.0);
    if (P.series_terms > 0u) {
        var power = df_mul(df_mul(u, u), u);
        for (var n = 0u; n < P.series_terms; n++) {
            var edge = cst(C_EDGES + n);
            if ((n & 1u) == 0u) {
                edge = df_mul(df_scaled(u, 2.0), edge);
            }
            bend = df_add(bend, df_mul(cst(C_COEFFICIENTS + n), df_sub(power, edge)));
            power = df_mul(power, u);
        }
    } else {
        let e = df_exp(df_mul(cst(C_BEND), u));
        let linear = df_mul(df_scaled(u, 2.0), cst(C_SINH_HALF));
        let sum = df_sub(df_sub(df_sub(e, cst(C_COSH_HALF)), linear),
                         df_scaled(df_mul(cst(C_K2), q), 0.5));
        bend = df_div(df_mul_f(sum, 6.0), cst(C_K3));
    }
    return df_add(df_mul(cst(C_CURVATURE), q), df_mul(cst(C_SKEW), bend));
}

fn cubic4(c: array<df, 4>, t: df) -> df {
    return df_add(c[0], df_mul(t, df_add(c[1], df_mul(t, df_add(c[2], df_mul(t, c[3]))))));
}
fn cubic4_slope(c: array<df, 4>, t: df) -> df {
    return df_add(c[1], df_mul(t, df_add(df_scaled(c[2], 2.0), df_mul(t, df_mul_f(c[3], 3.0)))));
}
fn cubic_at(at: u32, t: df) -> df {
    return cubic4(array<df, 4>(tab(at), tab(at + 2u), tab(at + 4u), tab(at + 6u)), t);
}
fn cubic_slope_at(at: u32, t: df) -> df {
    return cubic4_slope(array<df, 4>(tab(at), tab(at + 2u), tab(at + 4u), tab(at + 6u)), t);
}

fn relief(offset: u32, nx: u32, ny: u32, hu: df, hv: df, u: df, v: df) -> df {
    let uc = df_clamp(u, cst(C_BOUNDS), cst(C_BOUNDS + 2u));
    let vc = df_clamp(v, cst(C_BOUNDS + 1u), cst(C_BOUNDS + 3u));
    var tu = df_div(df_sub(uc, cst(C_BOUNDS)), hu);
    var tv = df_div(df_sub(vc, cst(C_BOUNDS + 1u)), hv);
    let column = u32(clamp(df_floor(tu).x, 0.0, f32(nx - 2u)));
    let row = u32(clamp(df_floor(tv).x, 0.0, f32(ny - 2u)));
    tu = df_sub(tu, df(f32(column), 0.0));
    tv = df_sub(tv, df(f32(row), 0.0));
    let cell = offset + 32u * (row * (nx - 1u) + column);
    let rows = array<df, 4>(cubic_at(cell, tu), cubic_at(cell + 8u, tu), cubic_at(cell + 16u, tu),
                            cubic_at(cell + 24u, tu));
    let value = cubic4(rows, tv);
    if (all(u == uc) && all(v == vc)) {
        return value;
    }
    let slopes = array<df, 4>(cubic_slope_at(cell, tu), cubic_slope_at(cell + 8u, tu),
                              cubic_slope_at(cell + 16u, tu), cubic_slope_at(cell + 24u, tu));
    let along_u = df_div(cubic4(slopes, tv), hu);
    let along_v = df_div(cubic4_slope(rows, tv), hv);
    let twist = df_div(df_div(cubic4_slope(slopes, tv), hu), hv);
    let du = df_sub(u, uc);
    let dv = df_sub(v, vc);
    var step_u = df(0.0, 0.0);
    var step_v = df(0.0, 0.0);
    if (du.x != 0.0) {
        step_u = df_mul(cst(C_REACH_U), df_tanh(df_div(du, cst(C_REACH_U))));
    }
    if (dv.x != 0.0) {
        step_v = df_mul(cst(C_REACH_V), df_tanh(df_div(dv, cst(C_REACH_V))));
    }
    return df_add(df_add(df_add(value, df_mul(along_u, step_u)), df_mul(along_v, step_v)),
                  df_mul(df_mul(twist, step_u), step_v));
}

fn rotated(row: u32, x: df, y: df, z: df) -> df {
    let r = C_ROTATION + 3u * row;
    return df_add(df_add(df_add(df_mul(cst(r), x), df_mul(cst(r + 1u), y)), df_mul(cst(r + 2u), z)),
                  cst(C_TRANSLATION + row));
}

fn model_forward(fx: df, fy: df) -> Point {
    let s = df_add(df_mul(fx, cst(C_COS_T)), df_mul(fy, cst(C_SIN_T)));
    let v = df_add(df_mul(-fx, cst(C_SIN_T)), df_mul(fy, cst(C_COS_T)));
    let u = unarc(s);
    let uc = df_clamp(u, df(-0.5, 0.0), df(0.5, 0.0));
    let twist = cst(C_TWIST);
    let taper = cst(C_TAPER);
    let at_edge = df_add(df_mul(twist, uc), df_mul(taper, df_sub(df_mul(uc, uc), df(0.25, 0.0))));
    let slope = df_add(twist, df_mul(df_scaled(taper, 2.0), uc));
    let cross_rate = df_add(at_edge, df_mul(slope, df_sub(u, uc)));
    var z = df_add(profile_depth(u), df_mul(v, cross_rate));
    var wx = u;
    var wy = v;
    if (P.has_z != 0u) {
        z = df_add(z, relief(P.off_z, P.z_nx, P.z_ny, cst(C_HU_Z), cst(C_HV_Z), u, v));
    }
    if (P.has_d != 0u) {
        wx = df_add(wx, relief(P.off_dx, P.d_nx, P.d_ny, cst(C_HU_D), cst(C_HV_D), u, v));
        wy = df_add(wy, relief(P.off_dy, P.d_nx, P.d_ny, cst(C_HU_D), cst(C_HV_D), u, v));
    }
    let cx = rotated(0u, wx, wy, z);
    let cy = rotated(1u, wx, wy, z);
    let cz = rotated(2u, wx, wy, z);
    if (!df_lt(cst(C_MIN_DEPTH), cz)) {
        return Point(cx, cy, false);
    }
    let x = df_div(cx, cz);
    let y = df_div(cy, cz);
    let ox = df_mul(df_add(x, df_mul(cst(C_CAMERA_SKEW), y)), cst(C_FOCAL));
    let oy = df_mul(df_mul(cst(C_ASPECT), y), cst(C_FOCAL));
    let radius2 = df_add(df_mul(ox, ox), df_mul(oy, oy));
    let normalizer = cst(C_NORMALIZER);
    let distortion = df_div(df_mul(cst(C_RADIAL), radius2), df_mul(normalizer, normalizer));
    let factor = df_add(df(1.0, 0.0), distortion);
    return Point(df_add(cst(C_PRINCIPAL_X), df_mul(ox, factor)),
                 df_add(cst(C_PRINCIPAL_Y), df_mul(oy, factor)), true);
}

fn affine(k: u32, x: df, y: df) -> df {
    return df_add(cst(k), df_add(df_mul(cst(k + 1u), x), df_mul(cst(k + 2u), y)));
}

fn to_base(px: df, py: df) -> Point {
    var x = px;
    var y = py;
    if (P.tps_count > 0u) {
        let scale = cst(C_TPS_SCALE);
        let nx = df_div(df_sub(px, cst(C_TPS_CX)), scale);
        let ny = df_div(df_sub(py, cst(C_TPS_CY)), scale);
        var dx = affine(C_AFFINE_X, nx, ny);
        var dy = affine(C_AFFINE_Y, nx, ny);
        for (var i = 0u; i < P.tps_count; i++) {
            let ex = df_sub(nx, tab(P.off_sites + 4u * i));
            let ey = df_sub(ny, tab(P.off_sites + 4u * i + 2u));
            let squared = df_add(df_mul(ex, ex), df_mul(ey, ey));
            if (squared.x > 1e-24) {
                let basis = df_mul(squared, df_log(squared));
                dx = df_add(dx, df_mul(tab(P.off_weights + 4u * i), basis));
                dy = df_add(dy, df_mul(tab(P.off_weights + 4u * i + 2u), basis));
            }
        }
        x = df_add(px, df_mul(dx, scale));
        y = df_add(py, df_mul(dy, scale));
    }
    if (P.has_keystone != 0u) {
        let k = C_KEYSTONE;
        let w = df_add(df_add(df_mul(cst(k + 6u), x), df_mul(cst(k + 7u), y)), cst(k + 8u));
        if (!df_lt(df(0.0, 0.0), w)) {
            return Point(x, y, false);
        }
        let hx = df_add(df_add(df_mul(cst(k), x), df_mul(cst(k + 1u), y)), cst(k + 2u));
        let hy = df_add(df_add(df_mul(cst(k + 3u), x), df_mul(cst(k + 4u), y)), cst(k + 5u));
        return Point(df_div(hx, w), df_div(hy, w), true);
    }
    return Point(x, y, true);
}

struct Mapped {
    point: vec2<f32>,
    valid: bool,
}

fn rounding_edge(a: df) -> bool {
    let step = bitcast<f32>(bitcast<u32>(abs(a.x)) & 0x7f800000u) * 0.000000059604644775390625;
    return step > 0.0 && abs(abs(a.y) - step) <= step * 0.000004;
}

fn source_point(x: u32, y: u32) -> Mapped {
    var px = x;
    var py = y;
    switch P.turns {
        case 1u: {
            px = P.unrot_w - 1u - y;
            py = x;
        }
        case 2u: {
            px = P.unrot_w - 1u - x;
            py = P.unrot_h - 1u - y;
        }
        case 3u: {
            px = y;
            py = P.unrot_h - 1u - x;
        }
        default: {}
    }
    let base = to_base(tab(P.off_colx + 2u * px), tab(P.off_rowy + 2u * py));
    if (!base.valid) {
        return Mapped(vec2<f32>(0.0), false);
    }
    let analysis = model_forward(base.x, base.y);
    if (!analysis.valid) {
        return Mapped(vec2<f32>(0.0), false);
    }
    let scale = cst(C_SCALE);
    let sx = df_div(analysis.x, scale);
    let sy = df_div(analysis.y, scale);
    if (P.cubic_variant == 3u && (rounding_edge(sx) || rounding_edge(sy))) {
        let index = 2u + atomicAdd(&status[1], 1u);
        if (index < arrayLength(&status)) {
            atomicStore(&status[index], (y-P.row0)*P.out_width+x);
        }
    }
    return Mapped(vec2<f32>(sx.x, sy.x), true);
}

fn funnel(lo: u32, hi: u32, shift: u32) -> u32 {
    return select((lo >> shift) | (hi << (32u - shift)), lo, shift == 0u);
}

fn source_row4(x: i32, y: i32) -> array<vec3<u32>, 4> {
    var result: array<vec3<u32>, 4>;
    if (u32(y) < P.win_row0 || u32(y) - P.win_row0 >= P.win_rows) {
        atomicAdd(&status[0], 1u);
        return result;
    }
    let offset = (u32(y) - P.win_row0) * P.src_step + u32(x) * 3u;
    let word = offset >> 2u;
    let shift = (offset & 3u) * 8u;
    let w0 = source[word];
    let w1 = source[word + 1u];
    let w2 = source[word + 2u];
    let w3 = source[word + 3u];
    let a = funnel(w0, w1, shift);
    let b = funnel(w1, w2, shift);
    let c = funnel(w2, w3, shift);
    result[0] = vec3<u32>(a & 255u, (a >> 8u) & 255u, (a >> 16u) & 255u);
    result[1] = vec3<u32>(a >> 24u, b & 255u, (b >> 8u) & 255u);
    result[2] = vec3<u32>((b >> 16u) & 255u, b >> 24u, c & 255u);
    result[3] = vec3<u32>((c >> 8u) & 255u, (c >> 16u) & 255u, c >> 24u);
    return result;
}

fn source_pixel(x: i32, y: i32) -> vec3<u32> {
    if (u32(x) >= P.src_w || u32(y) >= P.src_h) {
        return vec3<u32>(P.outside);
    }
    if (u32(y) < P.win_row0 || u32(y) - P.win_row0 >= P.win_rows) {
        atomicAdd(&status[0], 1u);
        return vec3<u32>(255u);
    }
    let offset = (u32(y) - P.win_row0) * P.src_step + u32(x) * 3u;
    let bits = funnel(source[offset >> 2u], source[(offset >> 2u) + 1u], (offset & 3u) * 8u);
    return vec3<u32>(bits & 255u, (bits >> 8u) & 255u, (bits >> 16u) & 255u);
}

fn border_row4(x: i32, y: i32) -> array<vec3<u32>, 4> {
    if (u32(y) < P.src_h && x >= 0 && x + 3 < i32(P.src_w)) {
        return source_row4(x, y);
    }
    var result: array<vec3<u32>, 4>;
    for (var j = 0; j < 4; j++) {
        result[j] = source_pixel(x + j, y);
    }
    return result;
}

fn cubic_fixed(m: vec2<f32>) -> vec3<u32> {
    let fx = i32(round(clamp(m.x * 32.0, -2.0e9, 2.0e9)));
    let fy = i32(round(clamp(m.y * 32.0, -2.0e9, 2.0e9)));
    let sx = clamp(fx >> 5u, -32768, 32767) - 1;
    let sy = clamp(fy >> 5u, -32768, 32767) - 1;
    let w = P.off_cubic + u32(((fy & 31) * 32 + (fx & 31)) * 16);
    let w_ = i32(P.src_w);
    let h_ = i32(P.src_h);
    let inside = u32(sx) < u32(max(w_ - 3, 0)) && u32(sy) < u32(max(h_ - 3, 0));
    if (!inside && (sx >= w_ || sx + 4 <= 0 || sy >= h_ || sy + 4 <= 0)) {
        return vec3<u32>(P.outside);
    }
    var sum = vec3<i32>(0);
    for (var i = 0; i < 4; i++) {
        let row = border_row4(sx, sy + i);
        for (var j = 0; j < 4; j++) {
            let weight = i32(tables[w + u32(i * 4 + j)]);
            sum += vec3<i32>(row[j]) * weight;
        }
    }
    let rounded = (sum + vec3<i32>(16384)) >> vec3<u32>(15u);
    return vec3<u32>(clamp(rounded, vec3<i32>(0), vec3<i32>(255)));
}

fn weights32(a: f32) -> vec4<f32> {
    let a2 = kept(a * a);
    let b = kept(1.0 - a);
    let b2 = kept(b * b);
    let w0 = kept(-0.75 * kept(a * b2));
    let w3 = kept(-0.75 * kept(a2 * b));
    let w1 = kept(fma(a2, kept(fma(1.25, a, -2.25)), 1.0));
    let w2 = kept(kept(kept(1.0 - w0) - w1) - w3);
    return vec4<f32>(w0, w1, w2, w3);
}

struct CubicCell {
    x: i32,
    y: i32,
    fraction: vec2<f32>,
    outside: bool,
}

fn cubic_cell(m: vec2<f32>) -> CubicCell {
    let big = vec2<f32>(f32(max(P.src_w, 16u)), f32(max(P.src_h, 16u)));
    let v = clamp(m, -big, 2.0 * big);
    let i = floor(v);
    let x = i32(i.x) - 1;
    let y = i32(i.y) - 1;
    let outside = u32(x + 4) >= P.src_w + 4u || u32(y + 4) >= P.src_h + 4u;
    return CubicCell(x, y, v - i, outside);
}

fn cubic_float(m: vec2<f32>) -> vec3<u32> {
    let cell = cubic_cell(m);
    if (cell.outside) {
        return vec3<u32>(P.outside);
    }
    let wx = weights32(cell.fraction.x);
    let wy = weights32(cell.fraction.y);
    var acc = vec3<f32>(0.0);
    for (var r = 0; r < 4; r++) {
        let row = border_row4(cell.x, cell.y + r);
        var sum = kept3(vec3<f32>(row[0]) * wx.x);
        sum = kept3(fma(vec3<f32>(row[1]), vec3<f32>(wx.y), sum));
        sum = kept3(fma(vec3<f32>(row[2]), vec3<f32>(wx.z), sum));
        sum = kept3(fma(vec3<f32>(row[3]), vec3<f32>(wx.w), sum));
        acc = kept3(fma(sum, vec3<f32>(wy[r]), acc));
    }
    return vec3<u32>(clamp(round(acc), vec3<f32>(0.0), vec3<f32>(255.0)));
}

fn half(x: f32) -> f32 {
    return kept(quantizeToF16(x));
}
fn half3(x: vec3<f32>) -> vec3<f32> {
    return kept3(quantizeToF16(x));
}
fn weights16(a: f32) -> vec4<f32> {
    let a2 = half(a * a);
    let b = half(1.0 - a);
    let b2 = half(b * b);
    let w0 = half(-0.75 * half(a * b2));
    let w3 = half(-0.75 * half(a2 * b));
    let w1 = half(fma(a2, half(fma(1.25, a, -2.25)), 1.0));
    let w2 = half(half(half(1.0 - w0) - w1) - w3);
    return vec4<f32>(w0, w1, w2, w3);
}

fn cubic_half(m: vec2<f32>) -> vec3<u32> {
    let cell = cubic_cell(m);
    if (cell.outside) {
        return vec3<u32>(P.outside);
    }
    let wx = weights16(half(cell.fraction.x));
    let wy = weights16(half(cell.fraction.y));
    var acc = vec3<f32>(0.0);
    for (var r = 0; r < 4; r++) {
        let row = border_row4(cell.x, cell.y + r);
        var sum = half3(vec3<f32>(row[0]) * wx.x);
        sum = half3(fma(vec3<f32>(row[1]), vec3<f32>(wx.y), sum));
        sum = half3(fma(vec3<f32>(row[2]), vec3<f32>(wx.z), sum));
        sum = half3(fma(vec3<f32>(row[3]), vec3<f32>(wx.w), sum));
        acc = half3(fma(sum, vec3<f32>(wy[r]), acc));
    }
    return vec3<u32>(clamp(round(acc), vec3<f32>(0.0), vec3<f32>(255.0)));
}

fn cubic_native(m: vec2<f32>) -> vec3<u32> {
    let cell = cubic_cell(m);
    if (cell.outside) {
        return vec3<u32>(P.outside);
    }
    let wx = vec4<CubicScalar>(weights16(half(cell.fraction.x)));
    let wy = vec4<CubicScalar>(weights16(half(cell.fraction.y)));
    var acc = vec3<CubicScalar>(0.0);
    for (var r = 0; r < 4; r++) {
        let row = border_row4(cell.x, cell.y + r);
        var sum = vec3<CubicScalar>(row[0]) * wx.x;
        sum = fma(vec3<CubicScalar>(row[1]), vec3<CubicScalar>(wx.y), sum);
        sum = fma(vec3<CubicScalar>(row[2]), vec3<CubicScalar>(wx.z), sum);
        sum = fma(vec3<CubicScalar>(row[3]), vec3<CubicScalar>(wx.w), sum);
        acc = fma(sum, vec3<CubicScalar>(wy[r]), acc);
    }
    return vec3<u32>(clamp(round(vec3<f32>(acc)), vec3<f32>(0.0), vec3<f32>(255.0)));
}

fn cubic(m: vec2<f32>) -> vec3<u32> {
    switch P.cubic_variant {
        case 0u: {
            return cubic_fixed(m);
        }
        case 2u: {
            return cubic_half(m);
        }
        case 3u: {
            return cubic_native(m);
        }
        default: {
            return cubic_float(m);
        }
    }
}

fn mask_pixel(x: i32, y: i32) -> i32 {
    if (u32(x) >= P.mask_w || u32(y) >= P.mask_h) {
        return 0;
    }
    let offset = u32(y) * P.mask_step + u32(x);
    return i32((mask[offset >> 2u] >> ((offset & 3u) * 8u)) & 255u);
}

fn page_mask(m: vec2<f32>) -> u32 {
    let w = i32(P.mask_w);
    let h = i32(P.mask_h);
    if (P.linear_variant == 0u) {
        let fx = i32(round(clamp(m.x * 32.0, -2.0e9, 2.0e9)));
        let fy = i32(round(clamp(m.y * 32.0, -2.0e9, 2.0e9)));
        let sx = clamp(fx >> 5u, -32768, 32767);
        let sy = clamp(fy >> 5u, -32768, 32767);
        if (sx >= w || sx + 1 < 0 || sy >= h || sy + 1 < 0) {
            return 0u;
        }
        let k = P.off_linear + u32(((fy & 31) * 32 + (fx & 31)) * 4);
        let sum = mask_pixel(sx, sy) * i32(tables[k]) +
                  mask_pixel(sx + 1, sy) * i32(tables[k + 1u]) +
                  mask_pixel(sx, sy + 1) * i32(tables[k + 2u]) +
                  mask_pixel(sx + 1, sy + 1) * i32(tables[k + 3u]);
        return u32(clamp((sum + 16384) >> 15u, 0, 255));
    }
    let i = floor(m);
    let x = i32(i.x);
    let y = i32(i.y);
    if (u32(x + 1) >= u32(w + 1) || u32(y + 1) >= u32(h + 1)) {
        return 0u;
    }
    let a = vec2<f32>(kept(m.x - i.x), kept(m.y - i.y));
    let p00 = f32(mask_pixel(x, y));
    let p01 = f32(mask_pixel(x + 1, y));
    let p10 = f32(mask_pixel(x, y + 1));
    let p11 = f32(mask_pixel(x + 1, y + 1));
    let v0 = kept(fma(a.x, p01 - p00, p00));
    let v1 = kept(fma(a.x, p11 - p10, p10));
    return u32(clamp(round(kept(fma(a.y, kept(v1 - v0), v0))), 0.0, 255.0));
}

fn pixel(x: u32, y: u32) -> vec4<u32> {
    let point = source_point(x, y);
    var bgr = vec3<u32>(P.outside);
    var page = 0u;
    if (point.valid && abs(point.point.x) < 1.0e7 && abs(point.point.y) < 1.0e7) {
        bgr = cubic(point.point);
        if (P.has_mask != 0u) {
            page = page_mask(point.point * P.scale);
        }
    }
    return vec4<u32>(bgr, page);
}

@compute @workgroup_size(16, 8, 1)
fn render(@builtin(global_invocation_id) id: vec3<u32>) {
    let x0 = id.x * 4u;
    if (id.y >= P.band_rows || x0 >= P.out_width) {
        return;
    }
    let y = P.row0 + id.y;
    var p: array<vec4<u32>, 4>;
    for (var k = 0u; k < 4u; k++) {
        if (x0 + k < P.out_width) {
            p[k] = pixel(x0 + k, y);
        }
    }
    let row = id.y * P.out_words;
    if (P.out_mode == 1u) {
        for (var k = 0u; k < 4u; k++) {
            if (x0 + k < P.out_width) {
                output[row + x0 + k] = p[k].x | (p[k].y << 8u) | (p[k].z << 16u) | (p[k].w << 24u);
            }
        }
        return;
    }
    let word = row + id.x * 3u;
    output[word] = p[0].x | (p[0].y << 8u) | (p[0].z << 16u) | (p[1].x << 24u);
    output[word + 1u] = p[1].y | (p[1].z << 8u) | (p[2].x << 16u) | (p[2].y << 24u);
    output[word + 2u] = p[2].z | (p[3].x << 8u) | (p[3].y << 16u) | (p[3].z << 24u);
}

@compute @workgroup_size(64, 1, 1)
fn calibrate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i == 0u) {
        let a = tables[P.off_test + 2u * P.test_count];
        output[P.test_count] = bitcast<u32>(kept(fma(a, a, -kept(a * a))));
    }
    if (i >= P.test_count) {
        return;
    }
    let m = vec2<f32>(tables[P.off_test + 2u * i], tables[P.off_test + 2u * i + 1u]);
    let bgr = cubic(m);
    let page = page_mask(m);
    output[i] = bgr.x | (bgr.y << 8u) | (bgr.z << 16u) | (page << 24u);
}

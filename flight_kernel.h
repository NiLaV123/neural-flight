// Shared by Clang and Metal. One invocation advances one bird for a control step.
// Arrays in State and Params are tightly packed float32, including on Metal.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
using V = float3;
#define LOCAL thread
#define MEM device
#define PARAM constant
#else
#include <cmath>
#include <algorithm>
using namespace std;
using V = float __attribute__((ext_vector_type(3)));
#define LOCAL
#define MEM
#define PARAM const
inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(V a) { return sqrt(dot(a, a)); }
#endif

struct State {
    float pos[3], vel[3], quat[4], omega[3], joints[9], target[9], qd[6];
    float work, acc[3], dom[3], energy, ring[3], normal[3], distance;
    float wind, direction[2], thermals[6][4];
};
struct Params {
    float h, steps, mass, body, drag, incidence, tail_min, tail_max;
    float shoulder[3], tail[3], inertia[3], radius[3], area[3], chord[3], weight[3];
    float low[9], high[9], rate[9], kp[3], kd[3], limit[3];
    float aero, offset[2], max_speed, reserve, weak, basal, food, cost, dt, min_start, max_start, spacing;
    float soaring, roughness, top, sink, max_wind, updraft[2], thermal_radius[2];
};

inline V load3(MEM const float *p) { return {p[0], p[1], p[2]}; }
inline void put(MEM float *p, V v) {
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
}
inline float clip(float x, float lo, float hi) { return min(max(x, lo), hi); }
inline float bound(float x, float limit) { return clip(x, -limit, limit); }

struct Basis {
    V x, y, z;
};
inline Basis orientation(float w, V v) {
    float x = v.x, y = v.y, z = v.z;
    return {{1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)},
            {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)},
            {2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)}};
}
inline V localize(Basis r, V v) { return {dot(r.x, v), dot(r.y, v), dot(r.z, v)}; }
inline V world(Basis r, V v) { return r.x * v.x + r.y * v.y + r.z * v.z; }

// Rx(flap) Rz(sweep) Ry(-twist). The span points outwards on either side.
struct Wing {
    V span, chord, normal, flap, sweep, twist;
};
inline Wing wing(float a, float b, float t, float sign) {
    float ca = cos(a), sa = sin(a), cb = cos(b), sb = sin(b), ct = cos(t), st = sin(t);
    V forward = {cb, ca * sb, sa * sb}, up = {0, -sa, ca}, lateral = {-sb, ca * cb, sa * cb};
    return {sign * lateral, ct * forward + st * up, ct * up - st * forward, {sign, 0, 0}, sign * up,
            -lateral};
}
inline V flow_force(Wing w, V u, float area) {
    u -= dot(u, w.span) * w.span;
    float speed = max(length(u), 1e-4f);
    V unit = u / speed;
    float a = atan2(-dot(u, w.normal), dot(u, w.chord));
    float blend = 1 / (1 + exp((.26f - fabs(a)) / .04f));
    float linear = 6.283185307f * a, s = sin(a);
    float cl = (1 - blend) * linear + blend * sin(2 * a);
    float cd = .02f + (1 - blend) * .06f * linear * linear + blend * 1.8f * s * s;
    V lift = w.normal - dot(w.normal, unit) * unit;
    float pressure = .6125f * speed * speed * area;
    return (pressure * cl) * (lift / max(length(lift), 1e-6f)) - (pressure * cd) * unit;
}

inline V motion(Wing w, V d, V speed) {
    return cross(w.flap, d) * speed.x + cross(w.sweep, d) * speed.y + cross(w.twist, d) * speed.z;
}

#ifdef __METAL_VERSION__
// The left and right wings have no direct coupling. Keep the four 3x3
// diagonal blocks and five off-diagonal blocks in registers on the GPU.
using Mat = float3x3;
struct System {
    Mat linear, angular, coupling;
    Mat joint[2], translation[2], rotation[2];
    V force, torque, hinge[2];
};
inline Mat diagonal(V d) { return Mat(V{d.x, 0, 0}, V{0, d.y, 0}, V{0, 0, d.z}); }
inline Mat lever(V d) { return Mat(V{0, -d.z, d.y}, V{d.z, 0, -d.x}, V{-d.y, d.x, 0}); }
inline void accumulate(thread System &a, int side, Wing w, V r, V d, V force, float mass) {
    Mat axes = Mat(w.flap, w.sweep, w.twist);
    a.force += force;
    a.torque += cross(r, force);
    a.hinge[side] += transpose(axes) * cross(d, force);
}

// The wing's point locations are linear combinations of span and chord.
// Sum their first and second moments once, then transform the moments into
// body coordinates instead of forming a Jacobian for each mass point.
inline Mat outer(V x, V y) { return Mat(x * y.x, x * y.y, x * y.z); }
inline Mat rotational(Mat second) { return Mat(second[0].x + second[1].y + second[2].z) - second; }
inline void add_inertia(thread System &a, int side, Wing w, V shoulder, constant Params &p) {
    float mass = 0, r = 0, x = 0, rr = 0, xx = 0, rx = 0;
    for (int b = 0; b < 3; b++) {
        float m = p.weight[b], radius = p.radius[b];
        float fwd = p.offset[0] * p.chord[b], aft = p.offset[1] * p.chord[b];
        mass += 2 * m;
        r += 2 * m * radius;
        x += m * (fwd + aft);
        rr += 2 * m * radius * radius;
        xx += m * (fwd * fwd + aft * aft);
        rx += m * radius * (fwd + aft);
    }
    V first = r * w.span + x * w.chord;
    Mat cross_term = outer(w.span, w.chord);
    Mat second =
        rr * outer(w.span, w.span) + xx * outer(w.chord, w.chord) + rx * (cross_term + transpose(cross_term));
    Mat shift = outer(first, shoulder);
    Mat axes = Mat(w.flap, w.sweep, w.twist);
    a.linear += Mat(mass);
    a.coupling += lever(first + mass * shoulder);
    a.angular += rotational(second + shift + transpose(shift) + mass * outer(shoulder, shoulder));
    a.translation[side] = lever(first) * axes;
    a.rotation[side] = rotational(second + shift) * axes;
    a.joint[side] = transpose(axes) * rotational(second) * axes;
}
// Invert a symmetric 3x3 block using its adjugate.
inline Mat inv3(Mat a) {
    V co = cross(a[1], a[2]);
    return Mat(co, cross(a[2], a[0]), cross(a[0], a[1])) * (1.f / dot(a[0], co));
}
struct Solution {
    V acc, dom, joint[2];
};
inline Solution solve_blocks(System a) {
    // Schur elimination of the two wing blocks, then translation.
    Mat left[2], right[2];
    for (int k = 0; k < 2; k++) {
        Mat inverse = inv3(a.joint[k]);
        left[k] = a.translation[k] * inverse;
        right[k] = a.rotation[k] * inverse;
        a.linear -= left[k] * transpose(a.translation[k]);
        a.coupling -= left[k] * transpose(a.rotation[k]);
        a.angular -= right[k] * transpose(a.rotation[k]);
        a.force -= left[k] * a.hinge[k];
        a.torque -= right[k] * a.hinge[k];
        a.hinge[k] = inverse * a.hinge[k];
    }
    Mat lin = inv3(a.linear), cross_block = transpose(a.coupling) * lin;
    Solution x;
    x.dom = inv3(a.angular - cross_block * a.coupling) * (a.torque - cross_block * a.force);
    x.acc = lin * (a.force - a.coupling * x.dom);
    for (int k = 0; k < 2; k++)
        x.joint[k] = a.hinge[k] - transpose(left[k]) * x.acc - transpose(right[k]) * x.dom;
    return x;
}
#else
// Factor only the lower triangle. Joint impacts prescribe delta velocities on
// stopped axes. Eliminate those columns first, then solve for the free axes.
struct System {
    float m[12][12], rhs[12];
};
inline void solve(LOCAL System &a, LOCAL float *x) {
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j <= i; j++) {
            float v = a.m[i][j];
            for (int k = 0; k < j; k++)
                v -= a.m[i][k] * a.m[j][k];
            a.m[i][j] = i == j ? 1 / sqrt(v) : v * a.m[j][j];
        }
        float y = a.rhs[i];
        for (int j = 0; j < i; j++)
            y -= a.m[i][j] * x[j];
        x[i] = y * a.m[i][i];
    }
    for (int i = 11; i >= 0; i--) {
        float y = x[i];
        for (int j = i + 1; j < 12; j++)
            y -= a.m[j][i] * x[j];
        x[i] = y * a.m[i][i];
    }
}

// Only nine of the twelve columns are nonzero for a given wing.
inline void accumulate(LOCAL System &a, int side, Wing w, V r, V d, V force, float mass) {
    V jac[9] = {{1, 0, 0},      {0, 1, 0},        {0, 0, 1},         {0, -r.z, r.y},   {r.z, 0, -r.x},
                {-r.y, r.x, 0}, cross(w.flap, d), cross(w.sweep, d), cross(w.twist, d)};
    for (int i = 0; i < 9; i++) {
        int row = i < 6 ? i : i + 3 * side;
        a.rhs[row] += dot(jac[i], force);
        if (mass > 0) {
            for (int j = 0; j <= i; j++)
                a.m[row][j < 6 ? j : j + 3 * side] += mass * dot(jac[i], jac[j]);
        }
    }
}

#endif

// Logarithmic wind profile plus the six Gaussian thermal columns. Recompute
// at each physics substep, including when a bird moves across a thermal.
inline V wind_at(MEM const State &s, PARAM Params &p, V pos) {
    float z = max(.3f, pos.z);
    float horizontal = s.wind * log(z / p.roughness) / log(10.f / p.roughness);
    float up = 0;
    for (int i = 0; i < 6; i++) {
        MEM const float *t = s.thermals[i];
        float x = pos.x - t[0], y = pos.y - t[1];
        up += t[2] * exp(-(x * x + y * y) / (t[3] * t[3]));
    }
    return {horizontal * s.direction[0], horizontal * s.direction[1],
            up / (1 + exp((z - p.top) / 8.f)) - p.sink};
}

template <bool dynamic_wings> inline void advance(MEM State &s, PARAM Params &p, MEM const float *action) {
    V pos = load3(s.pos), vel = load3(s.vel), om = load3(s.omega), q = load3(s.quat + 1);
    float qw = s.quat[0], h = p.h, work = 0;
    V inertia = {p.inertia[0], p.inertia[1], p.inertia[2]};
    V tail = {p.tail[0], p.tail[1], p.tail[2]};
    float j[9], target[9], speed[6];
    V prev[2];
    for (int i = 0; i < 9; i++) {
        j[i] = s.joints[i];
        s.target[i] = target[i] = p.low[i] + (bound(action[i], 1) + 1) * .5f * (p.high[i] - p.low[i]);
    }
    for (int i = 0; i < 6; i++)
        speed[i] = s.qd[i];
    float strength = p.weak + (1 - p.weak) * clip(s.energy / (.05f * p.reserve), 0, 1);
    if (!dynamic_wings) {
        prev[0] = wing(j[0], j[1], 0, 1).span;
        prev[1] = wing(-j[3], -j[4], 0, -1).span;
    }
    for (int step = 0; step < int(p.steps); step++) {
        Basis r = orientation(qw, q);
        V air = localize(r, p.soaring > 0 ? vel - wind_at(s, p, pos) : vel),
          gravity = localize(r, V{0, 0, -9.81f});
        for (int i = dynamic_wings ? 6 : 0; i < 9; i++)
            j[i] += bound(target[i] - j[i], p.rate[i] * h);
        Wing tw = wing(j[7], 0, j[6], 1);
        V ft = flow_force(tw, air + cross(om, tail), p.tail_min + (p.tail_max - p.tail_min) * j[8]);
        V force = ft - p.drag * length(air) * air, torque = cross(tail, ft) - cross(om, inertia * om);
        System a = {};
        for (int side = 0; side < 2; side++) {
            float sign = side == 0 ? 1.f : -1.f;
            int k = 3 * side;
            V sh = {p.shoulder[0], sign * p.shoulder[1], p.shoulder[2]};
            Wing w = wing(sign * j[k], sign * j[k + 1], j[k + 2] + p.incidence, sign);
            V rate = {speed[k], speed[k + 1], speed[k + 2]};
            Wing next;
            if (dynamic_wings)
                next = wing(sign * (j[k] + .001f * rate.x), sign * (j[k + 1] + .001f * rate.y),
                            j[k + 2] + .001f * rate.z + p.incidence, sign);
#ifdef __METAL_VERSION__
            if (dynamic_wings)
                add_inertia(a, side, w, sh, p);
#endif
            for (int b = 0; b < 3; b++) {
                V d = w.span * p.radius[b];
                if (dynamic_wings)
                    d += p.aero * p.chord[b] * w.chord;
                V point = sh + d;
                V v = dynamic_wings ? motion(w, d, rate) : (point - (sh + prev[side] * p.radius[b])) / h;
                V f = flow_force(w, air + cross(om, point) + v, p.area[b]);
                if (!dynamic_wings) {
                    force += f;
                    torque += cross(point, f);
                    continue;
                }
                accumulate(a, side, w, point, d, f, 0);
                for (int t = 0; t < 2; t++) {
                    float offset = p.offset[t] * p.chord[b];
                    V dm = w.span * p.radius[b] + offset * w.chord;
                    V dn = next.span * p.radius[b] + offset * next.chord;
                    V rm = sh + dm, vm = motion(w, dm, rate);
                    V bias = cross(om, cross(om, rm)) + 2.f * cross(om, vm) +
                             (motion(next, dn, rate) - vm) / .001f;
                    accumulate(a, side, w, rm, dm, p.weight[b] * (gravity - bias), p.weight[b]);
                }
            }
            prev[side] = w.span;
        }
        if (dynamic_wings) {
#ifdef __METAL_VERSION__
            a.linear += Mat(p.body + 1e-7f);
            a.angular += diagonal(inertia + 1e-7f);
            a.force += force + p.body * gravity;
            a.torque += torque;
            V tau[2], free_axis[2];
            for (int k = 0; k < 2; k++) {
                for (int b = 0; b < 3; b++) {
                    int i = 3 * k + b;
                    tau[k][b] =
                        bound(p.kp[b] * (target[i] - j[i]) - p.kd[b] * speed[i], p.limit[b] * strength);
                }
                a.hinge[k] += tau[k];
                a.joint[k] += Mat(1e-7f);
            }
            Solution u = solve_blocks(a), impulse = {};
            bool impact = false;
            for (int k = 0; k < 2; k++) {
                for (int b = 0; b < 3; b++) {
                    int i = 3 * k + b;
                    speed[i] = bound(speed[i] + u.joint[k][b] * h, p.max_speed);
                    float y = j[i] + speed[i] * h;
                    bool hit = (y <= p.low[i] && speed[i] < 0) || (y >= p.high[i] && speed[i] > 0);
                    free_axis[k][b] = hit ? 0.f : 1.f;
                    impact = impact || hit;
                }
            }
            if (impact) {
                // Fix stopped axes at zero and transfer their momentum to free coordinates.
                a.force = a.torque = V(0);
                for (int k = 0; k < 2; k++) {
                    V mask = free_axis[k],
                      stop = (1.f - mask) * V{speed[3 * k], speed[3 * k + 1], speed[3 * k + 2]};
                    Mat keep = diagonal(mask);
                    a.force += a.translation[k] * stop;
                    a.torque += a.rotation[k] * stop;
                    a.hinge[k] = mask * (a.joint[k] * stop);
                    a.translation[k] = a.translation[k] * keep;
                    a.rotation[k] = a.rotation[k] * keep;
                    a.joint[k] = keep * a.joint[k] * keep + diagonal(1.f - mask);
                }
                impulse = solve_blocks(a);
            }
            for (int k = 0; k < 2; k++) {
                for (int b = 0; b < 3; b++) {
                    int i = 3 * k + b;
                    speed[i] = free_axis[k][b] * (speed[i] + impulse.joint[k][b]);
                    j[i] = clip(j[i] + speed[i] * h, p.low[i], p.high[i]);
                    work += fabs(tau[k][b] * speed[i]) * h;
                }
            }
            put(s.acc, u.acc);
            put(s.dom, u.dom);
            vel += world(r, u.acc * h + impulse.acc);
            om += u.dom * h + impulse.dom;
#else
            float tau[6], u[12], dv[12] = {};
            for (int i = 0; i < 3; i++) {
                a.m[i][i] += p.body;
                a.m[i + 3][i + 3] += inertia[i];
                a.rhs[i] += force[i] + p.body * gravity[i];
                a.rhs[i + 3] += torque[i];
            }
            for (int i = 0; i < 12; i++)
                a.m[i][i] += 1e-7f;
            for (int i = 0; i < 6; i++) {
                int b = i % 3;
                tau[i] = bound(p.kp[b] * (target[i] - j[i]) - p.kd[b] * speed[i], p.limit[b] * strength);
                a.rhs[i + 6] += tau[i];
            }
            System factor = a;
            solve(factor, u);
            bool hit[6], impact = false;
            for (int i = 0; i < 6; i++) {
                speed[i] = bound(speed[i] + u[6 + i] * h, p.max_speed);
                float y = j[i] + speed[i] * h;
                hit[i] = (y <= p.low[i] && speed[i] < 0) || (y >= p.high[i] && speed[i] > 0);
                impact = impact || hit[i];
            }
            if (impact) {
                for (int i = 0; i < 12; i++)
                    a.rhs[i] = 0;
                for (int i = 6; i < 12; i++)
                    if (hit[i - 6]) {
                        for (int b = 0; b < 12; b++) {
                            int hi = max(i, b), lo = min(i, b);
                            a.rhs[b] += a.m[hi][lo] * speed[i - 6];
                            a.m[hi][lo] = 0;
                        }
                        a.m[i][i] = 1;
                        a.rhs[i] = 0;
                    }
                solve(a, dv);
            }
            for (int i = 0; i < 6; i++) {
                speed[i] = hit[i] ? 0 : speed[i] + dv[i + 6];
                j[i] = clip(j[i] + speed[i] * h, p.low[i], p.high[i]);
                work += fabs(tau[i] * speed[i]) * h;
            }
            V acc = {u[0], u[1], u[2]}, dom = {u[3], u[4], u[5]};
            put(s.acc, acc);
            put(s.dom, dom);
            vel += world(r, acc * h + V{dv[0], dv[1], dv[2]});
            om += dom * h + V{dv[3], dv[4], dv[5]};
#endif
        } else {
            vel += (world(r, force) + V{0, 0, -9.81f * p.mass}) / p.mass * h;
            om += torque / inertia * h;
        }
        pos += vel * h;
        for (int i = 0; i < 3; i++)
            om[i] = bound(om[i], 30);
        float nw = qw - .5f * h * dot(q, om);
        q += .5f * h * (qw * om + cross(q, om));
        float norm = sqrt(nw * nw + dot(q, q));
        qw = nw / norm;
        q /= norm;
    }
    put(s.pos, pos);
    put(s.vel, vel);
    put(s.omega, om);
    s.quat[0] = qw;
    put(s.quat + 1, q);
    for (int i = 0; i < 9; i++)
        s.joints[i] = j[i];
    for (int i = 0; i < 6; i++)
        s.qd[i] = speed[i];
    s.work = work;
}

inline void observe(MEM const State &s, PARAM Params &p, MEM float *o, bool full) {
    Basis r = orientation(s.quat[0], load3(s.quat + 1));
    V pos = load3(s.pos), delta = localize(r, load3(s.ring) - pos);
    float d = length(delta);
    put(o, localize(r, load3(s.vel)) / 10.f);
    put(o + 3, load3(s.omega) / 5.f);
    put(o + 6, localize(r, V{0, 0, -1}));
    put(o + 9, delta / max(d, .001f));
    o[12] = d / 20;
    for (int i = 0; i < 3; i++)
        o[13 + i] = bound(delta[i], 30) / 20;
    put(o + 16, localize(r, load3(s.normal)));
    o[19] = pos.z / 40;
    for (int i = 0; i < 9; i++) {
        o[20 + i] = (s.joints[i] - p.low[i]) / (p.high[i] - p.low[i]) * 2 - 1;
        o[29 + i] = (s.target[i] - p.low[i]) / (p.high[i] - p.low[i]) * 2 - 1;
    }
    if (full) {
        for (int i = 0; i < 6; i++)
            o[38 + i] = s.qd[i] / 30;
        o[44] = s.energy / p.reserve;
        if (p.soaring > 0) {
            put(o + 45, localize(r, wind_at(s, p, pos)) / 10.f);
            V nearest = {0, 0, 0};
            float best = 1e30f;
            for (int i = 0; i < 6; i++) {
                V offset = {s.thermals[i][0] - pos.x, s.thermals[i][1] - pos.y, 0};
                float square = dot(offset, offset);
                if (square < best) {
                    best = square;
                    nearest = offset;
                    o[51] = s.thermals[i][2] / 5.f;
                }
            }
            V relative = localize(r, nearest) / 50.f;
            for (int i = 0; i < 3; i++)
                o[48 + i] = bound(relative[i], 3);
        } else {
            for (int i = 45; i < 52; i++)
                o[i] = 0;
        }
    }
}

template <bool full>
inline void transition(MEM State &s, PARAM Params &p, MEM const float *act, MEM long *counts, MEM float *out,
                       MEM bool *flags, float radius, long timeout, long duration) {
    V start = load3(s.pos);
    advance<full>(s, p, act);
    ++counts[0];
    ++counts[1];
    V ring = load3(s.ring), normal = load3(s.normal), end = load3(s.pos), v = load3(s.vel);
    float d0 = dot(start - ring, normal), d1 = dot(end - ring, normal);
    bool passed =
        d0 < 0 && d1 >= 0 && length(start + (end - start) * (d0 / (d0 - d1 + 1e-8f)) - ring) < radius;
    float dist = length(ring - end);
    float effort = 0;
    for (int i = 0; i < 9; i++) {
        float u = bound(act[i], 1);
        effort += u * u;
    }
    bool crash = end.z < 0 || end.z > 150;
    for (int i = 0; i < 3; i++)
        crash = crash || !isfinite(end[i]) || !isfinite(v[i]);
    bool term = crash || counts[1] > timeout;
    bool trunc = counts[0] >= duration && !term;
    if (passed) {
        ++counts[2];
        counts[1] = 0;
    }
    if (p.basal > 0)
        s.energy = clip(s.energy - s.work - p.basal + (passed ? p.food : 0.f), 0, p.reserve);
    out[0] = bound(s.distance - dist, 1) + (passed ? 10.f : 0.f) - .002f * effort - p.cost * s.work -
             (crash ? 5.f : 0.f);
    s.distance = dist;
    out[1] = s.work / p.dt;
    out[2] = s.energy / p.reserve;
    flags[0] = term;
    flags[1] = trunc;
    flags[2] = passed;
    flags[3] = term || trunc;
}

#ifdef __METAL_VERSION__
// Keep random sampling in PyTorch so torch.manual_seed still controls runs.
inline void spawn(device State &s, constant Params &p, V origin, float heading, device const float *randoms,
                  uint n) {
    float yaw = heading + (2 * randoms[0] - 1) * 1.2217304764f;
    float radius = (18 + 17 * randoms[n]) * p.spacing;
    V point = origin + V{radius * cos(yaw), radius * sin(yaw), 7 * (2 * randoms[2 * n] - 1)};
    point.z = clip(point.z, 15, 70);
    V normal = point - origin;
    normal.z *= .5f;
    put(s.ring, point);
    put(s.normal, normal / length(normal));
    s.distance = length(point - load3(s.pos));
}
inline void update_thermals(device State &s, constant Params &p, device const float *randoms, uint n,
                            bool reset) {
    float near_radius = reset ? 0.f : 40.f;
    for (int k = 0; k < 6; k++) {
        device float *t = s.thermals[k];
        float dx = s.pos[0] - t[0], dy = s.pos[1] - t[1];
        if (!reset && dx * dx + dy * dy <= 130.f * 130.f)
            continue;
        device const float *u = randoms + 4 * k * n;
        float angle = u[0] * 6.283185307f, distance = near_radius + u[n] * (110.f - near_radius);
        t[0] = s.pos[0] + distance * cos(angle);
        t[1] = s.pos[1] + distance * sin(angle);
        t[2] = mix(p.updraft[0], p.updraft[1], u[2 * n]);
        t[3] = mix(p.thermal_radius[0], p.thermal_radius[1], u[3 * n]);
    }
}
inline void restart(device State *states, constant Params &p, device long *counts,
                    device const float *randoms, uint i, uint n) {
    device State &s = states[i];
    float yaw = randoms[i] * 3.141592654f, pitch = (2 * randoms[n + i] - 1) * .075f,
          roll = (2 * randoms[2 * n + i] - 1) * .1f;
    float cy = cos(yaw), sy = sin(yaw), cp = cos(pitch), sp = sin(pitch), cr = cos(roll), sr = sin(roll);
    V pos = {0, 0, 35 + 10 * randoms[3 * n + i]};
    V q = {cy * cp * sr - sy * sp * cr, cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr};
    s.quat[0] = cy * cp * cr + sy * sp * sr;
    put(s.quat + 1, q);
    V v = orientation(s.quat[0], q).x * (p.min_start + randoms[4 * n + i] * (p.max_start - p.min_start));
    put(s.pos, pos);
    put(s.vel, v);
    for (int k = 0; k < 3; k++) {
        counts[3 * i + k] = 0;
        s.omega[k] = s.acc[k] = s.dom[k] = 0;
    }
    for (int k = 0; k < 9; k++)
        s.joints[k] = s.target[k] = k == 8 ? .5f : 0.f;
    for (int k = 0; k < 6; k++)
        s.qd[k] = 0;
    s.energy = p.reserve;
    if (p.soaring > 0) {
        s.wind = randoms[8 * n + i] * p.max_wind;
        float direction = randoms[9 * n + i] * 6.283185307f;
        s.direction[0] = cos(direction);
        s.direction[1] = sin(direction);
        update_thermals(s, p, randoms + 10 * n + i, n, true);
    }
    spawn(s, p, pos, atan2(v.y, v.x), randoms + 5 * n + i, n);
}
kernel void reset_birds(device State *states, constant Params &p, device long *counts,
                        device const bool *mask, device const float *randoms,
                        uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    if (!mask[i])
        return;
    restart(states, p, counts, randoms, i, n);
}

// Write time-major PPO buffers before resetting finished episodes. Only a
// time-limit truncation needs a pre-reset observation for value bootstrapping.
kernel void finish_rollout_step(device State *states, constant Params &p, device long *counts,
                                device const float *results, device const bool *flags,
                                device const float *randoms, device float *episode_return,
                                device float *completed, device float *effort, device float *rewards,
                                device float *done, device float *next_obs, device float *terminal_obs,
                                device bool *truncated, constant long &step,
                                uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    long k = step * n + i;
    int width = FULL ? 52 : 38;
    bool ended = flags[4 * i + 3], timeout = flags[4 * i + 1];
    float reward = results[3 * i];
    episode_return[i] += reward;
    rewards[k] = reward;
    done[k] = ended ? 1.f : 0.f;
    effort[2 * k] = results[3 * i + 1];
    effort[2 * k + 1] = results[3 * i + 2];
    put(completed + 3 * k,
        ended ? V{episode_return[i], float(counts[3 * i]), float(counts[3 * i + 2])} : V{0, 0, 0});
    truncated[k] = timeout;
    if (timeout)
        observe(states[i], p, terminal_obs + width * k, FULL);
    if (ended) {
        episode_return[i] = 0;
        restart(states, p, counts, randoms, i, n);
    }
    observe(states[i], p, next_obs + width * i, FULL);
}
kernel void simulate(device State *states, constant Params &p, device const float *actions,
                     device long *counts, device float *results, device bool *flags, constant float &radius,
                     constant long &timeout, constant long &duration, device const float *randoms,
                     uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    transition<FULL>(states[i], p, actions + 9 * i, counts + 3 * i, results + 3 * i, flags + 4 * i, radius,
                     timeout, duration);
    if (p.soaring > 0)
        update_thermals(states[i], p, randoms + 3 * n + i, n, false);
    if (flags[4 * i + 2]) {
        V v = load3(states[i].vel);
        spawn(states[i], p, load3(states[i].ring), atan2(v.y, v.x), randoms + i, n);
    }
}
// Independent backward recurrences over the time-major PPO rollout.
kernel void advantages(device const float *reward, device const float *value, device const float *done,
                       device const float *last, device float *output, constant long &steps,
                       constant float &gamma, constant float &decay, uint i [[thread_position_in_grid]],
                       uint n [[threads_per_grid]]) {
    float next = last[i], gae = 0;
    for (long t = steps - 1; t >= 0; t--) {
        long k = t * n + i;
        float keep = 1 - done[k];
        float delta = reward[k] + gamma * next * keep - value[k];
        gae = delta + decay * keep * gae;
        output[k] = gae;
        next = value[k];
    }
}
kernel void observations(device const State *states, constant Params &p, device float *o,
                         uint i [[thread_position_in_grid]]) {
    observe(states[i], p, o + i * (FULL ? 52 : 38), FULL);
}
#else
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
template <class Function> void batch(int n, Function f) {
#ifdef __APPLE__
    if (n >= 128) {
        dispatch_apply((n + 31) / 32, DISPATCH_APPLY_AUTO, ^(size_t b) {
          for (int i = b * 32; i < min(n, int(b + 1) * 32); i++)
              f(i);
        });
        return;
    }
#endif
    for (int i = 0; i < n; i++)
        f(i);
}
static_assert(sizeof(Params) == 87 * 4 && sizeof(State) == 79 * 4 && sizeof(long) == 8);
extern "C" void simulate(State *states, const Params *p, const float *actions, long *counts, float *results,
                         bool *flags, float radius, long timeout, long duration, int n, bool full) {
    batch(n, [=](int i) {
        if (full)
            transition<true>(states[i], *p, actions + 9 * i, counts + 3 * i, results + 3 * i, flags + 4 * i,
                             radius, timeout, duration);
        else
            transition<false>(states[i], *p, actions + 9 * i, counts + 3 * i, results + 3 * i, flags + 4 * i,
                              radius, timeout, duration);
    });
}
extern "C" void observations(const State *states, const Params *p, float *o, int n, bool full) {
    batch(n, [=](int i) { observe(states[i], *p, o + i * (full ? 52 : 38), full); });
}
#endif

#if defined(__APPLE__) && !defined(__METAL_VERSION__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
// Fixed, read-only actor for a single bird. Use Accelerate for matrix-vector
// products and the ELU nonlinearity. Training still uses the PyTorch module.
extern "C" void policy(const float *obs, const float *weights, float *out, int width) {
    float a[256], b[256], negative[256];
    for (int i = 0; i < width; i++)
        a[i] = bound((obs[i] - weights[i]) / weights[i + width], 8);
    weights += 2 * width;
    float *x = a, *y = b;
    for (int size : {256, 256, 128, 9}) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, size, width, 1, weights, width, x, 1, 0, y, 1);
        weights += size * width;
        for (int i = 0; i < size; i++)
            y[i] += weights[i];
        weights += size;
        if (size == 9) {
            for (int i = 0; i < 9; i++)
                out[i] = y[i];
            break;
        }
        for (int i = 0; i < size; i++)
            negative[i] = min(y[i], 0.f);
        vvexpm1f(negative, negative, &size);
        for (int i = 0; i < size; i++)
            y[i] = y[i] < 0 ? negative[i] : y[i];
        swap(x, y);
        width = size;
    }
}
#endif

// Grid layout and value contract. All strides are counts of f32 values.
import super::contours::{Cell,corner};

public const INVALID_GRID = 1u;
public const BAD_SAMPLE = 2u;
public const CLIPPED = 3u;
// 4..6 are contour refusals.
public const CAPACITY = 7u;
public const RESOURCE = 8u;
public const INDEXED = 9u;
public const BUILD_FAILED = 10u;
public const NOT_SOLID = 11u;
public const VALID = 12u;

public struct Grid {
    size: vec3u,
    offset: u32,
    origin: vec3f,
    step: f32,
    row: u32,
    layer: u32,
    iso: f32,
    generation: u32,
    padding: u32,
    method: u32,
    capacity: u32,
    slots: u32,
}
public struct FieldReport {
    status: u32,
    generation: u32,
    method: u32,
    capacity: u32,
    samples: u32,
    cells: u32,
    sheets: u32,
    tunnels: u32,
    vertices: u32,
    faces: u32,
    first: u32,
    build: u32,
    solid: u32,
    epoch: u32,
    components: u32,
    ties: u32,
}
public alias Grids = ptr<storage,array<Grid>,read>;
public alias Values = ptr<storage,array<f32>,read>;

public fn supported(x: f32) -> bool {
    let bits = bitcast<u32>(x)&0x7fffffffu;
    return bits==0u || (bits>=0x00800000u && bits<=0x4e800000u);
}

public fn location(g: Grid, p: vec3u) -> vec3f {
    return g.origin+vec3f(p)*g.step;
}

public fn valid_grid(g: Grid, available: u32) -> bool {
    return valid_grid_up_to(g,available,262144u);
}

public fn valid_grid_up_to(g: Grid, available: u32, limit: u32) -> bool {
    if g.generation==0u || g.padding==0u || !supported(g.iso) ||
        !supported(g.step) || g.step<(1.0/1073741824.0) || any(g.size>vec3u(limit)) ||
        g.offset>=available || g.row<g.size.x || g.layer==0u ||
        any(g.size<vec3u(3u)) { return false; }
    for (var i=0u;i<3u;i++) {
        if g.padding>(g.size[i]-1u)/2u || !supported(g.origin[i]) { return false; }
    }
    if g.size.y>limit/g.size.x || g.size.z>limit/(g.size.x*g.size.y) ||
        g.size.y>g.layer/g.row { return false; }
    let n = available-g.offset;
    if g.size.z-1u>(n-1u)/g.layer { return false; }
    let last = (g.size.z-1u)*g.layer + (g.size.y-1u)*g.row;
    if last<(g.size.z-1u)*g.layer || last>n || g.size.x>n-last { return false; }
    return true;
}

public fn coordinates(g: Grid, index: u32) -> vec3u {
    return vec3u(index%g.size.x,(index/g.size.x)%g.size.y,index/(g.size.x*g.size.y));
}
public fn linear(g: Grid, p: vec3u) -> u32 {
    return p.x+g.size.x*(p.y+g.size.y*p.z);
}
public fn address(g: Grid,p: vec3u) -> u32 {
    return g.offset+p.x+p.y*g.row+p.z*g.layer;
}
public fn cell(g: Grid, p: vec3u, values: Values) -> Cell {
    var c: Cell;
    for (var i=0u;i<8u;i++) {
        c.values[i]=(*values)[address(g,p+corner(i))]-g.iso;
    }
    return c;
}
public fn check_node(g: Grid, p: vec3u, x: f32) -> u32 {
    let point = location(g,p);
    for (var i=0u;i<3u;i++) {
        if !supported(point[i]) { return INVALID_GRID; }
        if p[i]!=0u && point[i]<=g.origin[i]+f32(p[i]-1u)*g.step { return INVALID_GRID; }
    }
    let residual = x-g.iso;
    if !supported(x) || !supported(residual) || (residual==0.0 && x!=g.iso) { return BAD_SAMPLE; }
    if residual<=0.0 && (any(p<vec3u(g.padding)) || any(p>=g.size-vec3u(g.padding))) {
        return CLIPPED;
    }
    return 0u;
}

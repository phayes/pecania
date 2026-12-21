// For the first four cases the nearby points share one cell. Exact
// turns still have to choose a legal diagonal. The first ring is
// [0,3,4,5]. Its first tip wins on the square. In the concave
// variant the same diagonal is blocked by the interior point.
import pecania::workgroup::arrangement::{Patch,Graph,TurnGrid,Pieces};
import pecania::workgroup::rational::grid_corner;
import pecania::workgroup::internal::cut_paths::paths;
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::internal::splitter::turn_grid;

@group(0) @binding(0) var<storage,read_write> result:array<u32>;

@compute @workgroup_size(1)
fn quadrilaterals(@builtin(workgroup_id) id:vec3u) {
    let notch=(id.x&1u)!=0u;
    let mirror=(id.x&2u)!=0u;
    let tied=id.x<4u;
    let extent=select(16i,262144i,tied);
    // On the last four cases, moving the far corner from (5,5) to
    // (3,3) makes the diagonal from 0 to 4 strictly preferable.
    let tip=select(select(5i,3i,notch),select(4i,1i,notch),tied);
    let xy=array(vec2i(),vec2i(extent,0),vec2i(0,extent),vec2i(4,0),
                 vec2i(tip),vec2i(0,4));
    let masks=array(1u,2u,4u,3u,7u,5u);
    var p:Patch;
    p.n=6u;
    var row:FaceSplit;
    row.vertices=p.n;
    for(var i=0u;i<6u;i++){
        let point=vec3i(select(xy[i],xy[i].yx,mirror),0);
        p.exact[i]=grid_corner(point);
        row.corners[i].position=vec3f(point);
        p.masks[i]=masks[i];
    }
    p.required[3]=1u<<4u;
    p.required[4]=(1u<<3u)|(1u<<5u);
    p.required[5]=1u<<4u;
    var graph:Graph;
    var grid:TurnGrid;
    turn_grid(&row,2u,&grid);
    for(var i=3u;i<6u;i++){
        if all(grid.xy[i]==grid.xy[0])!=tied {return;}
    }
    var pieces:Pieces;
    if !paths(&p,&graph,&grid,2u,select(1i,-1i,mirror),&pieces) || pieces.count!=5u {return;}
    var adjacent=0u;
    for(var i=0u;i<pieces.count;i++){
        let t=pieces.triangles[i].xyz;
        if any(t==vec3u()) {
            adjacent|=(1u<<t.x)|(1u<<t.y)|(1u<<t.z);
        }
    }
    result[id.x]=adjacent;
}

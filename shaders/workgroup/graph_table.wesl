// Placement experiment for the fused ranked splitter. A lane owns
// a whole table from first use through the last repair. No lane ever
// updates part of a vec4u owned by another lane.
import workgroup::context::WORKGROUP_SIZE;
import super::arrangement::{VERTICES,PIECES};
@if(bench_table_borrow)
import super::verify_split::Neighbors;

@if(!fused_boolean || !boundary_order || bench_split_cost || bench_trial_index || bench_retile || (bench_table_borrow && bench_first_only))
const_assert false;

const WORDS=VERTICES*VERTICES;
const_assert WORDS%4u==0u;
@if(!bench_table_borrow)
@group(0) @binding(21) var<storage,read_write> tables:array<u32>;
@if(bench_table_borrow)
@group(0) @binding(9) public var<storage,read_write> borrowed:array<Neighbors>;

var<private> origin:u32;
var<private> column:u32;
@if(bench_table_trace)
var<private> traffic:vec4u;

public fn open_table(index:u32,base:u32,capacity:u32,lane:u32)->bool {
    @if(bench_table_trace) {traffic=vec4u();}
    let size=WORKGROUP_SIZE*WORDS;
    @if(bench_table_borrow) {
        let rows=(size+4u*PIECES-1u)/(4u*PIECES);
        let length=arrayLength(&borrowed);
        if rows>capacity || base>length || rows>length-base {return false;}
        origin=base;
    }
    @if(!bench_table_borrow) {
        if index>=arrayLength(&tables)/size {return false;}
        origin=index*size;
    }
    column=lane;
    return true;
}

fn address(i:u32)->u32 {
    @if(!bench_table_striped) return column*WORDS+i;
    @if(bench_table_striped && !bench_table_borrow) return i*WORKGROUP_SIZE+column;
    @if(bench_table_striped && bench_table_borrow)
    return 4u*((i/4u)*WORKGROUP_SIZE+column)+i%4u;
}

public fn table_read(i:u32)->u32 {
    @if(bench_table_trace) {traffic.y++;}
    let w=address(i);
    @if(bench_table_borrow) return borrowed[origin+w/(4u*PIECES)].links[(w/4u)%PIECES][w%4u];
    @if(!bench_table_borrow) return tables[origin+w];
}

public fn table_write(i:u32,v:u32) {
    @if(bench_table_trace) {traffic.z++;}
    let w=address(i);
    @if(bench_table_borrow) {borrowed[origin+w/(4u*PIECES)].links[(w/4u)%PIECES][w%4u]=v;}
    @if(!bench_table_borrow) {tables[origin+w]=v;}
}

public fn clear_table() {
    @if(bench_table_trace) {traffic.x++;}
    for(var i=0u;i<WORDS;i++){table_write(i,0u);}
}

@if(bench_table_trace)
public fn traffic_counts()->vec4u {return traffic;}

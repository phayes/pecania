// The origin keeps 17 bits for the two original meshes (at most
// 2 * 65536 faces). A nonzero page number selects a sparse donor row.
// Page zero is the ordinary FaceSplit representation.
import package::boolean::arrangement::VERTICES;
import package::boolean::split_face::Splits;

public const LIMIT=128u;
public const PER_PAGE=(VERTICES-3u)/3u;
public const SPILLED=0x53504c31u;
public const PAGE_SHIFT=23u;

public fn page_row(faces:Splits,source:u32,origin:u32)->u32 {
    let page=(origin>>PAGE_SHIFT)&255u;
    if page==0u {return source;}
    return source+(*faces)[source].pieces[0].x+page-1u;
}

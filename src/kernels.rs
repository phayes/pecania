// Included by both build.rs and the host bindings. One row per pipeline.
macro_rules! kernel_file {
    ($domain:ident::$module:ident $(.$suffix:ident)?) => {
        concat!(stringify!($domain), "_", stringify!($module), $("_", stringify!($suffix),)? ".wgsl")
    };
}

// Each row describes one pipeline. Read it from left to right.
//
// ID(override name: type = WGSL ID) => domain::module.variant [WESL features] entry,
// storage bindings, output row type or dynamic uniform size, scratch(bytes, words per lane).
//
// The override and variant are optional. Device uniforms come before storage
// bindings. R means read-only, W means read/write and O means a read/write report.
//
// WorkgroupConfig already counts the arrays and allocator state. For scratch,
// round each remaining shared variable separately before adding its size in
// bytes. The second argument counts ordinary words per lane.
kernels! {
    Validate(pillow: bool = 1001) => topology::validate [mesh_read_only] validate, [R, W, O], row!(ValidationReport), scratch(112, 0);
    Inspect(pillow: bool = 1001) => topology::inspection [mesh_read_only] inspect, [R, W, W, W, W, W, O], row!(InspectionReport), scratch(112, 2);
    Summarize => mesh::summary [mesh_read_only] summarize, [R, O], row!(SummaryReport), scratch(16, 2);
    Legalize(limit: u32 = 1000) => edit::legalize [] legalize, [W, W, W, R, R, O], row!(LegalizationReport), scratch(192, 0);
    Build => mesh::build [] build, [W, W, W, R, R, O], row!(BuildReport), scratch(32, 1);
    Faces => mesh::faces [mesh_read_only] by_mesh, [R, R, W, O], row!(FaceReport), scratch(0, 0);
    FaceJobs => mesh::faces [mesh_read_only] by_job, [R, R, W, O, R], row!(FaceReport), scratch(0, 0);
    Publish => mesh::positions [mesh_read_only] publish, [R, R, R, O], row!(VertexReport), scratch(0, 0);
    Smooth => surface::smooth [mesh_read_only] relax, [R, R, R, W, R, R, O], row!(VertexReport), scratch(0, 1);
    Normals => surface::normals [mesh_read_only] normals, [R, R, R, W, R, O], row!(VertexReport), scratch(0, 1);
    Analyze => surface::analysis [mesh_read_only] analyze, [R, R, R, R, R, W, W, O], row!(AnalysisReport), scratch(0, 1);
    Frozen => surface::frozen [mesh_read_only] relax_frozen, [R, R, R, W, R, R, R, O], row!(VertexReport), scratch(0, 1);
    RelaxStart => surface::relax_start [mesh_read_only] start, [R, R, R, W, R, R, W, O], row!(RelaxationReport), scratch(0, 0);
    RelaxStep => surface::relax_step [mesh_read_only] advance, [R, R, W, R, R, O], row!(RelaxationReport), scratch(16, 1);
    RelaxFinish => surface::relax_finish [mesh_read_only] finish, [R, R, W, W, O], row!(VertexReport), scratch(0, 0);
    CaptureSurface => surface::capture [mesh_read_only] capture, [R, R, R, R, W, O], row!(SurfaceReport), scratch(0, 1);
    ProjectVertices => surface::project [mesh_read_only] project, [R, R, R, R, R, R, W, O], row!(ProjectionReport), scratch(0, 1);
    PublishProjection => surface::publish [mesh_read_only] publish, [R, R, R, R, W, W, O], row!(VertexReport), scratch(0, 0);
    Boundaries => topology::boundaries [mesh_read_only] boundaries, [R, W, W, O], row!(BoundaryReport), scratch(16, 1);
    Components => topology::components [mesh_read_only] components, [R, W, W, O], row!(ComponentReport), scratch(16, 1);
    EdgeRing => topology::edge_ring [] edge_ring, [R, W, W, W, W], Device(16), scratch(0, 4);
    VertexCorners => topology::vertex_corners [] vertex_corners, [R, R, W, W], Device(16), scratch(0, 0);
    VertexFans => topology::vertex_fans [] vertex_fans, [R, R, R, R, R, W, W], Device(16), scratch(0, 0);
    FanNormals => surface::fan_normals [] fan_normals, [R, R, R, R, W, W], Device(16), scratch(0, 0);
    FanSmooth => surface::fan_smooth [] fan_smooth, [R, R, R, R, R, W, W], Device(16), scratch(0, 0);
    FanCurvature => surface::fan_curvature [] fan_curvature, [R, R, R, R, W, W], Device(16), scratch(0, 0);
    SurfaceAreas => surface::surface_areas [] surface_areas, [R, R, W, W, W, W], Device(32), scratch(0, 4);
    DrawSamples => surface::draw_samples [] draw_samples, [R, R, R, R, W], Device(32), scratch(0, 0);
    FaceComponents => topology::face_components [] face_components, [R, R, R, W, W, W, W, W], Device(64), scratch(0, 1);
    OrientTriangles => topology::orient_triangles [] orient_triangles, [R, R, R, W, W, W, W, W], Device(16), scratch(0, 4);
    Regions => topology::regions[mesh_read_only] regions, [R, R, W, W, O], row!(RegionReport), scratch(16, 1);
    Curvature => surface::curvature [mesh_read_only] curvature, [R, R, R, R, W, W, W, O], row!(CurvatureReport), scratch(0, 2);

    Begin => spatial::begin [] prepared_begin, [O], row!(PreparedReport), scratch(0, 0);
    Gather => spatial::gather [mesh_read_only] prepared_gather, [R, R, R, R, W, W, O], row!(PreparedReport), scratch(16, 1);
    Sort => spatial::sort [] prepared_sort, [W, W, W, O], row!(PreparedReport), scratch(16, 4);
    Plan => spatial::plan [] prepared_plan, [R, W, O], row!(PreparedReport), scratch(0, 0);
    Fit => spatial::fit [] prepared_fit, [R, R, W, O], row!(PreparedReport), scratch(16, 1);
    SortDevice => spatial::sort_device [] prepared_sort_device, [W, W, W, W], Device(64), radix_sort(0, 4);
    PlanDevice => spatial::plan_device [] prepared_plan_device, [R, W, R], Device(16), scratch(0, 0);
    FitDevice => spatial::fit_device [] prepared_fit_device, [R, R, W, W], Device(16), scratch(0, 0);
    Nearest => spatial::nearest [] prepared_nearest, [R, R, R, R, R, R, O], row!(QueryHit), scratch(16, 0);
    NearestKeys => spatial::nearest_keys [] prepared_nearest_keys, [R, R, R, W], Device(16), scratch(0, 0);
    SampleJobs => spatial::sample_jobs [] sample_jobs, [R, R, W], Device(16), scratch(0, 0);
    SurfaceDistance => spatial::surface_distance [] surface_distance, [R, W, W], Device(16), scratch(0, 4);
    Raycast => spatial::raycast [] prepared_raycast, [R, R, R, R, R, O], row!(RayHit), scratch(0, 0);
    Winding => spatial::winding [] prepared_winding, [R, R, R, R, R, O], row!(PointWinding), scratch(0, 0);
    Overlaps => spatial::overlaps [] prepared_overlaps, [R, R, R, R, R, W, O], row!(BoxReport), scratch(0, 0);
    Contacts => spatial::contacts [] prepared_contacts, [R, R, R, R, R, O], row!(ContactReport), scratch(0, 1);
    Rebase => spatial::rebase [] prepared_rebase, [R, O], row!(PreparedReport), scratch(0, 0);
    Close => field::close [] prepared_close, [R, R, W, W, O], row!(ClosingReport), scratch(0, 1);
    Compose => field::compose [] prepared_compose, [R, R, R, R, R, R, W, O], row!(BlendReport), scratch(0, 1);
    CheckField => field::check [] prepared_check_field, [W, R, R, R, R, O], row!(FieldReport), scratch(0, 0);
    Extract => field::extract [] prepared_extract, [R, R, W, W, W, W, O], row!(FieldReport), scratch(0, 1);
    ExtractDevice => field::extract_device [] prepared_extract_device, [R, R, W, W, W, W, W, O], row!(FieldReport), scratch(16, 1);
    Weld => mesh::weld [] weld, [R, R, W, W, W, W, O], row!(WeldReport), scratch(0, 1);
    WeldDevice => mesh::weld_device [] weld_device, [R, W, W, W, W, W, W], Device(64), scratch(0, 1);
    CleanTriangles => mesh::clean [] clean_triangles, [R, R, W, W, W, W, W, W], Device(64), scratch(0, 4);
    Certify => boolean::certify[] prepared_certify, [W, R, R, R, R, O], row!(BooleanReport), scratch(0, 0);
    PublishIndexed => mesh::publish_indexed [mesh_read_only] publish_indexed, [R, R, R, R, R, R, O], row!(VertexReport), scratch(0, 0);
    XorCaptures => boolean::xor_captures [] prepared_xor_captures, [O], row!(PreparedReport), scratch(0, 0);
    XorChecks => boolean::xor_checks [] prepared_xor_checks, [O], row!(SolidReport), scratch(0, 0);
    MeshChecks => boolean::mesh_checks [] mesh_checks, [R, R, R, R, R, W, W, O], row!(MeshCheckReport), scratch(128, 0);
    Index => boolean::index [] prepared_index, [R, R, R, W, W, W, W, O], row!(BooleanReport), scratch(0, 1);
    IndexWide => boolean::index.wide [wide_split] prepared_index, [R, R, R, W, W, W, W, O], row!(BooleanReport), scratch(0, 1);
    Match => boolean::seam_match [] prepared_match, [R, R, R, R, R, R, W, O], row!(SeamReport), scratch(16, 1);
    Zip => boolean::seam_zip [] prepared_zip, [R, W, R, W, W, W, O], row!(SeamReport), scratch(16, 1);
    Resolve => boolean::seam_resolve [] prepared_resolve, [R, R, R, O], row!(RefinementReport), scratch(0, 0);
    Cleanup => boolean::cleanup [] prepared_cleanup, [R, R, R, R, R, R, W, O], row!(CleanupReport), scratch(0, 1);
    CleanupWide => boolean::cleanup.wide [wide_split] prepared_cleanup, [R, R, R, R, R, R, W, O], row!(CleanupReport), scratch(0, 1);
    Repack => boolean::repack [] prepared_repack, [R, W, W, W, W, W, W, O], row!(BooleanReport), scratch(0, 1);
    Select => boolean::select [] prepared_select, [R, R, R, R, R, R, W, O], row!(BooleanReport), scratch(0, 1);
    SelectWide => boolean::select.wide [wide_split] prepared_select, [R, R, R, R, R, R, W, O], row!(BooleanReport), scratch(0, 1);
    Classify => boolean::classify [] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyWide => boolean::classify.wide [wide_split] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyLinked => boolean::classify.linked [deferred_quality, linked_only] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyLinkedWide => boolean::classify.linked_wide [deferred_quality, linked_only, wide_split] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyDeferred => boolean::classify.deferred [deferred_quality] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyDeferredWide => boolean::classify.deferred_wide [deferred_quality, wide_split] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    Verify => boolean::verify [] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyIndexed => boolean::verify.indexed [indexed_verify, adaptive_verify] prepared_verify, [R, R, R, W, R, R, O], row!(RefinementReport), scratch(0, 1);
    VerifyIndexedWide => boolean::verify.indexed_wide [indexed_verify, adaptive_verify, wide_split] prepared_verify, [R, R, R, W, R, R, O], row!(RefinementReport), scratch(0, 1);
    VerifyWide => boolean::verify.wide [wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyReuse => boolean::verify.reuse [reuse_contacts] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyReuseWide => boolean::verify.reuse_wide [reuse_contacts, wide_split] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyReuseDeferred => boolean::verify.reuse_deferred [reuse_contacts, deferred_quality] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyReuseDeferredWide => boolean::verify.reuse_deferred_wide [reuse_contacts, deferred_quality, wide_split] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyLinked => boolean::verify.linked [deferred_quality, linked_only] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyLinkedWide => boolean::verify.linked_wide [deferred_quality, linked_only, wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyIncident => boolean::verify.incident [deferred_quality, linked_only, local_links] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifyIncidentWide => boolean::verify.incident_wide [deferred_quality, linked_only, local_links, wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifyDeferred => boolean::verify.deferred [deferred_quality] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifySweep => boolean::verify.sweep [deferred_quality, local_links] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifySweepWide => boolean::verify.sweep_wide [deferred_quality, local_links, wide_split, local_contact_signs] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifyDeferredWide => boolean::verify.deferred_wide [deferred_quality, wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    Corefine => boolean::corefine [] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineFirst => boolean::corefine.first [compact_first] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineRetry => boolean::corefine.retry [wide_split, retry_dense] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineWide => boolean::corefine.wide [wide_split] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineRanked => boolean::corefine.ranked [DEFERRED_SPLIT, ranked_ears, boundary_order] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineRankedWide => boolean::corefine.ranked_wide [DEFERRED_SPLIT, ranked_ears, boundary_order, wide_split] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineDeferred => boolean::corefine.deferred [DEFERRED_SPLIT] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineDeferredWide => boolean::corefine.deferred_wide [DEFERRED_SPLIT, wide_split] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    Cuts => boolean::cuts [] prepared_cuts, [R, R, R, R, R, R, W, O], row!(PairReport), scratch(0, 1);
    Candidates => boolean::candidates [] prepared_candidates, [R, R, R, R, R, R, W, O], row!(PairReport), scratch(0, 1);
    Distance => spatial::distance [] prepared_distance, [R, R, R, R, R, R, O], row!(DistanceHit), scratch(0, 0);
    Solid => spatial::solid [] prepared_solid, [R, R, R, R, R, R, O], row!(SolidReport), scratch(0, 1);
    One => boolean::one_shot [ONE_SHOT, DEFERRED_SPLIT, optional_weights] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(304);
    OneWide => boolean::one_shot.wide [ONE_SHOT, DEFERRED_SPLIT, optional_weights, wide_split] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(304);
    OneSubgroups => boolean::one_shot.subgroups [ONE_SHOT, DEFERRED_SPLIT, optional_weights, subgroups] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(352);
    OneWideSubgroups => boolean::one_shot.wide_subgroups [ONE_SHOT, DEFERRED_SPLIT, optional_weights, wide_split, subgroups] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(352);

    BatchPrepare => simplification::batch_prepare [] simplify_batch_prepare, [R, R, R, R, R, W, W, W], Device(112), scratch(0, 0);
    BatchScan => simplification::batch_scan [] simplify_batch_scan, [W], Device(112), scratch(16, 1);
    BatchFan => simplification::batch_fan [] simplify_batch_fan, [W, W, W], Device(112), scratch(0, 0);
    BatchShape => simplification::batch_shape [] simplify_batch_shape, [W, W, W], Device(112), scratch(0, 0);
    BatchPick => simplification::batch_pick [] simplify_batch_pick, [W, W, W], Device(112), scratch(0, 0);
    BatchChoose => simplification::batch_choose [] simplify_batch_choose, [W, W, W], Device(112), scratch(0, 0);
    BatchApply => simplification::batch_apply [] simplify_batch_apply, [W, W, W], Device(112), scratch(0, 0);
    BatchPublish => simplification::batch_publish [] simplify_batch_publish, [R, W, W, W, W, W], Device(112), scratch(0, 0);
    BatchFit => simplification::batch_fit [] simplify_batch_fit, [W, W, W, W], Device(112), scratch(0, 0);

    MeshletsArrange(phase: u32 = 1000) => meshlets::arrange [] meshlets_arrange, [R, R, W, W, R, W], Device(16), scratch(0, 6);
    MeshletsBegin => meshlets::begin [] meshlets_begin, [R, R, W, W, O], row!(MeshletReport), scratch(16, 6);
    MeshletsAdvance => meshlets::advance [] meshlets_advance, [R, W, O], row!(MeshletReport), scratch(112, 0);
    MeshletsTotal => meshlets::total [] meshlets_total, [R, W, O], row!(MeshletReport), scratch(0, 0);
    MeshletsCopy => meshlets::copy [] meshlets_copy, [R, W, R, W, W, W, O], row!(MeshletReport), scratch(0, 0);
    MeshletsFinish => meshlets::finish [] meshlets_finish, [R, R, W, W, W, O], row!(MeshletReport), scratch(0, 0);
    MeshletsGather => meshlets::gather [] meshlets_gather, [R, R, R, W, W], Device(16), scratch(0, 0);
    MeshletsLink => meshlets::link [] meshlets_link, [R, R, R, W, W, R, W], Device(16), scratch(0, 0);
    MeshletsGroup => meshlets::group [] meshlets_group, [R, R, R, W, W, W], Device(16), scratch(16, 2);
    MeshletsLock => meshlets::lock [] meshlets_lock, [R, R, R, R, R, W, W, R], Device(16), scratch(0, 0);
    MeshletsMeasure => meshlets::measure [] meshlets_measure, [R, R, R, W, W], Device(16), scratch(0, 0);
    MeshletsEncode => meshlets::encode [] meshlets_encode, [R, R, R, R, W], Device(16), scratch(0, 0);
    MeshletsDecode => meshlets::decode [] meshlets_decode, [R, R, R, W, W, O], row!(DecodeStatus), scratch(0, 0);

    RemeshStart =>remeshing::start [] remesh_start, [W, W, R, R, R, R, O], words::<15>(), scratch(0, 0);
    RemeshSeed => remeshing::seed [mesh_read_only] remesh_seed, [R, R, W, W, O], words::<15>(), scratch(0, 0);
    RemeshTags => remeshing::tags [mesh_read_only] remesh_tags, [R, R, R, R, W, W, W, O], words::<15>(), scratch(0, 0);
    RemeshPrepare => remeshing::prepare [mesh_read_only] remesh_prepare, [R, R, R, W, W, R, W, O], words::<14>(), scratch(16, 1);
    RemeshChoose => remeshing::choose [mesh_read_only] remesh_choose, [R, R, R, R, R, O], words::<14>(), scratch(16, 1);
    RemeshEdit => remeshing::edit [] remesh_edit, [W, W, W, W, W, W, W, O], words::<14>(), scratch(16, 0);
    RemeshBegin => remeshing::begin [mesh_read_only] remesh_begin, [R, R, R, O], words::<16>(), scratch(0, 0);
    RemeshRelax => remeshing::relax [mesh_read_only] remesh_relax, [R, R, R, R, R, W, W, O], words::<16>(), scratch(16, 1);
    RemeshAssess => remeshing::assess [mesh_read_only] remesh_assess, [R, R, R, O], words::<16>(), scratch(16, 1);
    RemeshDecide => remeshing::decide [mesh_read_only] remesh_decide, [R, R, O], words::<15>(), scratch(0, 0);
    RemeshSave => remeshing::save [] remesh_save, [W, W, W, R, W, R, W, O], words::<15>(), scratch(0, 0);
    RemeshFinish => remeshing::finish [mesh_read_only] remesh_finish, [R, R, R, R, W, O], row!(RemeshingReport), scratch(0, 1);

    SortIndices => parallel::device_sort [] sort_indices, [R, W, W], Device(48), radix_sort(0, 1);
}

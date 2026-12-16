// Included by both build.rs and the host bindings. One row per pipeline.
macro_rules! kernel_file {
    ($module:ident $(.$suffix:ident)?) => {
        concat!("flat_", stringify!($module), $("_", stringify!($suffix),)? ".wgsl")
    };
}

// ID (optional override name, type and WGSL ID) => module[.variant] [WESL features] entry,
// storage bindings, row type or dynamic uniform size, workgroup scratch.
// R = read, W = read/write, O = read/write report. Device uniforms precede storage.
// scratch(other shared bytes, ordinary words/lane). WorkgroupConfig accounts
// for the arrays and allocator state. Round other shared variables individually.
kernels! {
    Validate(pillow: bool = 1001) => validate [mesh_read_only] validate, [R, W, O], row!(ValidationReport), scratch(112, 0);
    Inspect(pillow: bool = 1001) => inspection [mesh_read_only] inspect, [R, W, W, W, W, W, O], row!(InspectionReport), scratch(112, 2);
    Summarize => summary [mesh_read_only] summarize, [R, O], row!(SummaryReport), scratch(16, 2);
    Legalize(limit: u32 = 1000) => legalize [] legalize, [W, W, W, R, R, O], row!(LegalizationReport), scratch(192, 0);
    Build => build [] build, [W, W, W, R, R, O], row!(BuildReport), scratch(32, 1);
    Faces => faces [mesh_read_only] by_mesh, [R, R, W, O], row!(FaceReport), scratch(0, 0);
    FaceJobs => faces [mesh_read_only] by_job, [R, R, W, O, R], row!(FaceReport), scratch(0, 0);
    Publish => positions [mesh_read_only] publish, [R, R, R, O], row!(VertexReport), scratch(0, 0);
    Smooth => smooth [mesh_read_only] relax, [R, R, R, W, R, R, O], row!(VertexReport), scratch(0, 1);
    Normals => normals [mesh_read_only] normals, [R, R, R, W, R, O], row!(VertexReport), scratch(0, 1);
    Analyze => analysis [mesh_read_only] analyze, [R, R, R, R, R, W, W, O], row!(AnalysisReport), scratch(0, 1);
    Frozen => frozen [mesh_read_only] relax_frozen, [R, R, R, W, R, R, R, O], row!(VertexReport), scratch(0, 1);
    RelaxStart => relax_start [mesh_read_only] start, [R, R, R, W, R, R, W, O], row!(RelaxationReport), scratch(0, 0);
    RelaxStep => relax_step [mesh_read_only] advance, [R, R, W, R, R, O], row!(RelaxationReport), scratch(16, 1);
    RelaxFinish => relax_finish [mesh_read_only] finish, [R, R, W, W, O], row!(VertexReport), scratch(0, 0);
    CaptureSurface => surface_capture [mesh_read_only] capture, [R, R, R, R, W, O], row!(SurfaceReport), scratch(0, 1);
    ProjectVertices => surface_project [mesh_read_only] project, [R, R, R, R, R, R, W, O], row!(ProjectionReport), scratch(0, 1);
    PublishProjection => surface_publish [mesh_read_only] publish, [R, R, R, R, W, W, O], row!(VertexReport), scratch(0, 0);
    Boundaries => boundaries [mesh_read_only] boundaries, [R, W, W, O], row!(BoundaryReport), scratch(16, 1);
    Components => components [mesh_read_only] components, [R, W, W, O], row!(ComponentReport), scratch(16, 1);
    Regions => regions [mesh_read_only] regions, [R, R, W, W, O], row!(RegionReport), scratch(16, 1);
    Curvature => curvature [mesh_read_only] curvature, [R, R, R, R, W, W, W, O], row!(CurvatureReport), scratch(0, 2);

    Begin => prepared_begin [] prepared_begin, [O], row!(PreparedReport), scratch(0, 0);
    Gather => prepared_gather [mesh_read_only] prepared_gather, [R, R, R, R, W, W, O], row!(PreparedReport), scratch(16, 1);
    Plan => prepared_plan [] prepared_plan, [R, W, O], row!(PreparedReport), scratch(0, 0);
    Fit => prepared_fit [] prepared_fit, [R, R, W, R, O], row!(PreparedReport), scratch(0, 0);
    Nearest => prepared_nearest [] prepared_nearest, [R, R, R, R, R, O], row!(QueryHit), scratch(0, 0);
    Raycast => prepared_raycast [] prepared_raycast, [R, R, R, R, R, O], row!(RayHit), scratch(0, 0);
    Overlaps => prepared_overlaps [] prepared_overlaps, [R, R, R, R, R, W, O], row!(BoxReport), scratch(0, 0);
    Contacts => prepared_contacts [] prepared_contacts, [R, R, R, R, R, O], row!(ContactReport), scratch(0, 1);
    Rebase => prepared_rebase [] prepared_rebase, [R, O], row!(PreparedReport), scratch(0, 0);
    Close => prepared_close [] prepared_close, [R, R, W, W, O], row!(ClosingReport), scratch(0, 1);
    Compose => prepared_compose [] prepared_compose, [R, R, R, R, R, R, W, O], row!(BlendReport), scratch(0, 1);
    CheckField => prepared_check_field [] prepared_check_field, [W, R, R, R, R, O], row!(FieldReport), scratch(0, 0);
    Extract => prepared_extract [] prepared_extract, [R, R, W, W, W, W, O], row!(FieldReport), scratch(0, 1);
    ExtractDevice => prepared_extract_device [] prepared_extract_device, [R, R, W, W, W, W, W, O], row!(FieldReport), scratch(16, 1);
    Weld => weld [] weld, [R, R, W, W, W, W, O], row!(WeldReport), scratch(0, 1);
    Certify => prepared_certify [] prepared_certify, [W, R, R, R, R, O], row!(BooleanReport), scratch(0, 0);
    PublishIndexed => publish_indexed [mesh_read_only] publish_indexed, [R, R, R, R, R, R, O], row!(VertexReport), scratch(0, 0);
    XorCaptures => prepared_xor_captures [] prepared_xor_captures, [O], row!(PreparedReport), scratch(0, 0);
    XorChecks => prepared_xor_checks [] prepared_xor_checks, [O], row!(SolidReport), scratch(0, 0);
    MeshChecks => mesh_checks [] mesh_checks, [R, R, R, R, R, W, O], row!(MeshCheckReport), scratch(80, 0);
    Index => prepared_index [] prepared_index, [R, R, R, W, W, W, W, O], row!(BooleanReport), scratch(0, 1);
    IndexWide => prepared_index.wide [wide_split] prepared_index, [R, R, R, W, W, W, W, O], row!(BooleanReport), scratch(0, 1);
    Match => prepared_match [] prepared_match, [R, R, R, R, R, R, W, O], row!(SeamReport), scratch(16, 1);
    Zip => prepared_zip [] prepared_zip, [R, W, R, W, W, W, O], row!(SeamReport), scratch(16, 1);
    Resolve => prepared_resolve [] prepared_resolve, [R, R, R, O], row!(RefinementReport), scratch(0, 0);
    Cleanup => prepared_cleanup [] prepared_cleanup, [R, R, R, R, R, R, W, O], row!(CleanupReport), scratch(0, 1);
    CleanupWide => prepared_cleanup.wide [wide_split] prepared_cleanup, [R, R, R, R, R, R, W, O], row!(CleanupReport), scratch(0, 1);
    Repack => prepared_repack [] prepared_repack, [R, W, W, W, W, W, W, O], row!(BooleanReport), scratch(0, 1);
    Select => prepared_select [] prepared_select, [R, R, R, R, R, R, W, O], row!(BooleanReport), scratch(0, 1);
    SelectWide => prepared_select.wide [wide_split] prepared_select, [R, R, R, R, R, R, W, O], row!(BooleanReport), scratch(0, 1);
    Classify => prepared_classify [] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyWide => prepared_classify.wide [wide_split] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyLinked => prepared_classify.linked [deferred_quality, linked_only] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyLinkedWide => prepared_classify.linked_wide [deferred_quality, linked_only, wide_split] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyDeferred => prepared_classify.deferred [deferred_quality] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    ClassifyDeferredWide => prepared_classify.deferred_wide [deferred_quality, wide_split] prepared_classify, [R, R, R, R, W, W, W, O], row!(ClassificationReport), scratch(16, 1);
    Verify => prepared_verify [] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyIndexed => prepared_verify.indexed [indexed_verify, adaptive_verify] prepared_verify, [R, R, R, W, R, R, O], row!(RefinementReport), scratch(0, 1);
    VerifyIndexedWide => prepared_verify.indexed_wide [indexed_verify, adaptive_verify, wide_split] prepared_verify, [R, R, R, W, R, R, O], row!(RefinementReport), scratch(0, 1);
    VerifyWide => prepared_verify.wide [wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyReuse => prepared_verify.reuse [reuse_contacts] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyReuseWide => prepared_verify.reuse_wide [reuse_contacts, wide_split] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyReuseDeferred => prepared_verify.reuse_deferred [reuse_contacts, deferred_quality] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyReuseDeferredWide => prepared_verify.reuse_deferred_wide [reuse_contacts, deferred_quality, wide_split] prepared_verify, [R, R, R, W, R, R, R, O], row!(RefinementReport), scratch(512, 1);
    VerifyLinked => prepared_verify.linked [deferred_quality, linked_only] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyLinkedWide => prepared_verify.linked_wide [deferred_quality, linked_only, wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifyIncident => prepared_verify.incident [deferred_quality, linked_only, local_links] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifyIncidentWide => prepared_verify.incident_wide [deferred_quality, linked_only, local_links, wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifyDeferred => prepared_verify.deferred [deferred_quality] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    VerifySweep => prepared_verify.sweep [deferred_quality, local_links] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifySweepWide => prepared_verify.sweep_wide [deferred_quality, local_links, wide_split, local_contact_signs] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(8192, 1);
    VerifyDeferredWide => prepared_verify.deferred_wide [deferred_quality, wide_split] prepared_verify, [R, R, R, W, O], row!(RefinementReport), scratch(0, 1);
    Corefine => prepared_corefine [] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineFirst => prepared_corefine.first [compact_first] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineRetry => prepared_corefine.retry [wide_split, retry_dense] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineWide => prepared_corefine.wide [wide_split] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineRanked => prepared_corefine.ranked [DEFERRED_SPLIT, ranked_ears, boundary_order] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineRankedWide => prepared_corefine.ranked_wide [DEFERRED_SPLIT, ranked_ears, boundary_order, wide_split] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineDeferred => prepared_corefine.deferred [DEFERRED_SPLIT] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    CorefineDeferredWide => prepared_corefine.deferred_wide [DEFERRED_SPLIT, wide_split] prepared_corefine, [R, R, R, R, R, R, W, O], row!(RefinementReport), scratch(4096, 1);
    Cuts => prepared_cuts [] prepared_cuts, [R, R, R, R, R, R, W, O], row!(PairReport), scratch(0, 1);
    Candidates => prepared_candidates [] prepared_candidates, [R, R, R, R, R, R, W, O], row!(PairReport), scratch(0, 1);
    Distance => prepared_distance [] prepared_distance, [R, R, R, R, R, R, O], row!(DistanceHit), scratch(0, 0);
    Solid => prepared_solid [] prepared_solid, [R, R, R, R, R, R, O], row!(SolidReport), scratch(0, 1);
    One => prepared_one [ONE_SHOT, DEFERRED_SPLIT, optional_weights] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(304);
    OneWide => prepared_one.wide [ONE_SHOT, DEFERRED_SPLIT, optional_weights, wide_split] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(304);
    OneSubgroups => prepared_one.subgroups [ONE_SHOT, DEFERRED_SPLIT, optional_weights, subgroups] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(352);
    OneWideSubgroups => prepared_one.wide_subgroups [ONE_SHOT, DEFERRED_SPLIT, optional_weights, wide_split, subgroups] prepared_one, [R, R, R, R, R, R, W, W, W, W, W, W, W, W, W, W, W, W, R, O], row!(BooleanReport), one_shot(352);

    SimplifyPrepare => simplify_prepare [mesh_read_only] prepare, [R, R, R, R, W, R, O], row!(simplify::Job), scratch(0, 0);
    SimplifyStart => simplify_start [] initialize, [W, R, R, W, W, R, W, O], row!(simplify::Job), scratch(16, 1);
    SimplifyOne => simplify_one [] advance, [W, W, W, W, W, O], row!(simplify::Job), scratch(16, 1);
    SimplifyBatch => simplify_batch [] advance, [W, W, W, W, W, W, O], row!(simplify::Job), scratch(16, 1);
    SimplifyFinish => simplify_finish [mesh_read_only] finish, [R, R, R, W, W, W, O], row!(SimplificationReport), scratch(0, 0);

    RemeshStart => remesh_start [] remesh_start, [W, W, R, R, R, R, O], words::<15>(), scratch(0, 0);
    RemeshSeed => remesh_seed [mesh_read_only] remesh_seed, [R, R, W, W, O], words::<15>(), scratch(0, 0);
    RemeshTags => remesh_tags [mesh_read_only] remesh_tags, [R, R, R, R, W, W, W, O], words::<15>(), scratch(0, 0);
    RemeshPrepare => remesh_prepare [mesh_read_only] remesh_prepare, [R, R, R, W, W, R, W, O], words::<14>(), scratch(16, 1);
    RemeshChoose => remesh_choose [mesh_read_only] remesh_choose, [R, R, R, R, R, O], words::<14>(), scratch(16, 1);
    RemeshEdit => remesh_edit [] remesh_edit, [W, W, W, W, W, W, W, O], words::<14>(), scratch(16, 0);
    RemeshBegin => remesh_begin [mesh_read_only] remesh_begin, [R, R, R, O], words::<16>(), scratch(0, 0);
    RemeshRelax => remesh_relax [mesh_read_only] remesh_relax, [R, R, R, R, R, W, W, O], words::<16>(), scratch(16, 1);
    RemeshAssess => remesh_assess [mesh_read_only] remesh_assess, [R, R, R, O], words::<16>(), scratch(16, 1);
    RemeshDecide => remesh_decide [mesh_read_only] remesh_decide, [R, R, O], words::<15>(), scratch(0, 0);
    RemeshSave => remesh_save [] remesh_save, [W, W, W, R, W, R, W, O], words::<15>(), scratch(0, 0);
    RemeshFinish => remesh_finish [mesh_read_only] remesh_finish, [R, R, R, R, W, O], row!(RemeshingReport), scratch(0, 1);

    SortIndices => device_sort [] sort_indices, [R, W, W], Device(48), radix_sort();
}

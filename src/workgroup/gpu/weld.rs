use super::{
    DEFAULT_LANES, Input, Kernel, ReportPass, ReportReadback, SetupError, input, params, storage,
};
use crate::workgroup::{
    WeldBy, WeldReport,
    gpu::{Runtime, binding},
};

/// Stable weld for one vertex stream. Re-encoding replaces all outputs.
#[derive(Debug)]
#[must_use = "encode the weld before consuming the maps"]
pub struct WeldPass {
    pass: ReportPass<WeldReport>,
    unique: wgpu::Buffer,
    remap: wgpu::Buffer,
    source: wgpu::Buffer,
}

impl Runtime {
    /// Weld the first `count` 16-byte storage rows in first-occurrence order.
    /// Bind at least one row even for zero count. The input stays unchanged.
    /// A single workgroup processes all rows. For triangle soup the remap
    /// contains the index data. Copy to a draw buffer for rendering. Check
    /// [crate::workgroup::WeldStatus::Welded] before consuming any output.
    /// Welding can collapse faces or join shells. Validate topology separately.
    pub fn weld(
        &self,
        rows: &wgpu::Buffer,
        count: u32,
        by: WeldBy,
    ) -> Result<WeldPass, SetupError> {
        let device = &self.0.device;
        let n = u64::from(count.max(1));
        binding("weld rows", rows, 16 * n, &device.limits())?;
        let job = params(device, &[count, by as u32]);
        let unique = storage(device, "unique vertices", 16 * n);
        let remap = storage(device, "old to new", 4 * n);
        let source = storage(device, "new to old", 4 * n);
        let pass = self.0.pipeline(Kernel::Weld, DEFAULT_LANES)?.bind_rows(
            1,
            1,
            [
                input("weld job", &job),
                input("vertices", rows),
                Input {
                    name: "weld table",
                    buffer: None,
                    bytes: 8 * n,
                },
                input("remap", &remap),
                input("source", &source),
                input("unique", &unique),
            ],
            None,
            None,
        )?;
        Ok(WeldPass {
            pass,
            unique,
            remap,
            source,
        })
    }
}

impl WeldPass {
    /// Record the weld and replace the report and live output prefixes.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// Original 16-byte representative rows, one per output vertex.
    pub fn unique(&self) -> &wgpu::Buffer {
        &self.unique
    }
    /// One dense u32 vertex ID per input row.
    pub fn remap(&self) -> &wgpu::Buffer {
        &self.remap
    }
    /// First input row index (u32) per output vertex.
    pub fn source(&self) -> &wgpu::Buffer {
        &self.source
    }
    /// One 16-byte [WeldReport] in storage with copy-source usage.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }
    /// Prepare an asynchronous copy of the report. Encode the copy after the weld.
    pub fn prepare_readback(&self) -> Result<ReportReadback<WeldReport>, SetupError> {
        self.pass.prepare_readback()
    }
}

//! Explicit report copies. The application submits and drives device progress.
use super::{
    AnalysisReport, BoundaryReport, BuildReport, ComponentReport, CurvatureReport, FaceReport,
    InspectionReport, LegalizationReport, ProjectionReport, RelaxationReport, RemeshingReport,
    ReportPass, SetupError, SimplificationReport, SummaryReport, SurfaceReport, ValidationReport,
    VertexReport,
};
use futures_channel::oneshot;
use std::fmt;

mod sealed {
    pub trait Sealed {}
}

/// A fixed-size result produced by a packaged compute pass. This sealed
/// trait covers the report types for inspection, queries and edits.
pub trait GpuReport: sealed::Sealed + Sized {
    /// Size of one slot in the output buffer.
    const BYTES: usize;

    /// Decode exactly one slot. Refusals are valid results.
    fn from_bytes(slot: &[u8]) -> Option<Self>;
}

macro_rules! reports {
    ($($report:ty),*) => {$(
        impl sealed::Sealed for $report {}

        impl GpuReport for $report {
            const BYTES: usize = <$report>::BYTES;

            fn from_bytes(slot: &[u8]) -> Option<Self> {
                <$report>::from_bytes(slot)
            }
        }
    )*};
}

reports!(
    crate::workgroup::PreparedReport,
    crate::workgroup::ClosingReport,
    crate::workgroup::BlendReport,
    crate::workgroup::WeldReport,
    crate::workgroup::CleanReport,
    crate::workgroup::CornerReport,
    crate::workgroup::EdgeReport,
    crate::workgroup::PieceReport,
    crate::workgroup::OrientReport,
    crate::workgroup::VertexFieldReport,
    crate::workgroup::SurfaceAreaReport,
    crate::workgroup::SurfaceSample,
    crate::workgroup::SurfaceDistanceReport,
    crate::workgroup::MeshletReport,
    crate::workgroup::DecodeStatus,
    crate::workgroup::FieldReport,
    crate::workgroup::BooleanReport,
    crate::workgroup::MeshCheckReport,
    crate::workgroup::ClassificationReport,
    crate::workgroup::RegionReport,
    crate::workgroup::RefinementReport,
    crate::workgroup::PairReport,
    crate::workgroup::DistanceHit,
    crate::workgroup::SolidReport,
    crate::workgroup::ContactReport,
    crate::workgroup::QueryHit,
    crate::workgroup::RayHit,
    crate::workgroup::PointWinding,
    crate::workgroup::BoxReport,
    AnalysisReport,
    BoundaryReport,
    BuildReport,
    ComponentReport,
    CurvatureReport,
    FaceReport,
    InspectionReport,
    LegalizationReport,
    ProjectionReport,
    SurfaceReport,
    RelaxationReport,
    RemeshingReport,
    SimplificationReport,
    SummaryReport,
    ValidationReport,
    VertexReport
);

/// Failure to schedule or consume a report copy. A mesh-level refusal
/// is returned as a typed report and does not discard neighboring slots.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ReadbackError {
    /// A previous copy has not been consumed yet.
    Busy,
    /// No copy has been recorded since the last result was consumed.
    NotEncoded,
    /// The callback was dropped, for example by abandoning the recording.
    Canceled,
    /// Device mapping failed. Prepare a new readback after device recovery.
    Map(wgpu::BufferAsyncError),
    /// The mapped range was unavailable. Prepare a new readback.
    Range(wgpu::MapRangeError),
    /// An unwritten or malformed slot. No partial vector is returned.
    InvalidReport { mesh: u32 },
}

impl fmt::Display for ReadbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => f.write_str("consume the previous report copy before recording another"),
            Self::NotEncoded => f.write_str("no report copy is pending"),
            Self::Canceled => f.write_str("the report copy was canceled"),
            Self::Map(error) => error.fmt(f),
            Self::Range(error) => error.fmt(f),
            Self::InvalidReport { mesh } => write!(f, "invalid GPU report for mesh {mesh}"),
        }
    }
}

impl std::error::Error for ReadbackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Map(error) => Some(error),
            Self::Range(error) => Some(error),
            _ => None,
        }
    }
}

type Mapped = Result<(), wgpu::BufferAsyncError>;

#[derive(Debug)]
enum State {
    Idle,
    // Empty batches have no callback and complete immediately.
    Pending(Option<oneshot::Receiver<Mapped>>),
    Failed(ReadbackError),
}

impl State {
    fn pending(&mut self) -> Result<Option<&mut oneshot::Receiver<Mapped>>, ReadbackError> {
        match self {
            Self::Idle => Err(ReadbackError::NotEncoded),
            Self::Pending(receiver) => Ok(receiver.as_mut()),
            Self::Failed(error) => Err(error.clone()),
        }
    }
}

/// Reusable staging for one pass. Record the copy after the pass and before
/// its reports are overwritten. Only the written prefix is copied. The
/// caller submits the encoder and drives device polling. Use one staging
/// allocation per in-flight copy. Discard the copy if submission fails.
/// A successful mapping can still expose old reports after a failed
/// submission or a missing write. Check revisions where applicable.
///
/// On native targets, check wgpu errors and require a submission index.
/// Browser WebGPU always returns `None`, so use the application's WebGPU
/// error handling there.
///
/// ```no_run
/// use pecania::{wgpu, workgroup::{SummaryReport, gpu::SummaryPass}};
/// async fn read(device: &wgpu::Device, queue: &wgpu::Queue, pass: &SummaryPass)
///     -> Result<Vec<SummaryReport>, Box<dyn std::error::Error>> {
///     let mut copy = pass.prepare_readback()?;
///     let mut encoder = device.create_command_encoder(&Default::default());
///     pass.encode(&mut encoder);
///     copy.encode(&mut encoder)?;
///     queue.submit([encoder.finish()]).ok_or("native submission failed")?;
///     // Native example. The application's event loop drives device.poll.
///     Ok(copy.readback().await?)
/// }
/// ```
#[derive(Debug)]
#[must_use = "record a report copy with encode, then submit and consume it"]
pub struct ReportReadback<R> {
    source: wgpu::Buffer,
    staging: Option<wgpu::Buffer>,
    state: State,
    decode: fn(&[u8]) -> Option<R>,
}

impl<R: GpuReport> ReportPass<R> {
    /// Allocate reusable staging for exactly [Self::output_bytes]. Caller-owned
    /// report storage needs COPY_SRC. Empty passes need no staging or copy usage.
    /// Does not record the pass, submit, map or wait.
    pub fn prepare_readback(&self) -> Result<ReportReadback<R>, SetupError> {
        debug_assert_eq!(self.output_bytes(), u64::from(self.len()) * R::BYTES as u64);
        ReportReadback::for_rows(&self.device, self.reports(), self.len())
    }
}

impl<R: GpuReport> ReportReadback<R> {
    pub(super) fn for_rows(
        device: &wgpu::Device,
        source: &wgpu::Buffer,
        count: u32,
    ) -> Result<Self, SetupError> {
        let staging = if count == 0 {
            None
        } else {
            if !source.usage().contains(wgpu::BufferUsages::COPY_SRC) {
                return Err(SetupError::MissingCopyUsage {
                    resource: "reports",
                });
            }

            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mesh report readback"),
                size: u64::from(count) * R::BYTES as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }))
        };
        Ok(ReportReadback {
            source: source.clone(),
            staging,
            state: State::Idle,
            decode: R::from_bytes,
        })
    }
}

impl<R: GpuReport> ReportReadback<R> {
    pub(super) fn with_decoder(mut self, decode: fn(&[u8]) -> Option<R>) -> Self {
        self.decode = decode;
        self
    }

    /// Copy the current reports and request a map on submission. No queue
    /// access, device polling or GPU allocation. A second call before
    /// consuming the result returns [ReadbackError::Busy] without recording.
    /// After abandoning an encoder, collect [ReadbackError::Canceled] before
    /// reuse. An empty copy completes immediately and records no commands.
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder) -> Result<(), ReadbackError> {
        match &self.state {
            State::Idle => {}
            State::Pending(_) => return Err(ReadbackError::Busy),
            State::Failed(error) => return Err(error.clone()),
        }
        let pending = self.staging.as_ref().map(|staging| {
            let (send, receive) = oneshot::channel();
            encoder.copy_buffer_to_buffer(&self.source, 0, staging, 0, staging.size());
            encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, .., move |status| {
                let _ = send.send(status);
            });
            receive
        });
        self.state = State::Pending(pending);
        Ok(())
    }

    /// Consume the reports if ready. Returns `Ok(None)` while pending.
    /// This never polls the device. As with manual readback, the caller
    /// must ensure successful submission and fresh writes to the source.
    pub fn try_readback(&mut self) -> Result<Option<Vec<R>>, ReadbackError> {
        let result = match self.state.pending()? {
            Some(receiver) => match receiver.try_recv() {
                Ok(None) => return Ok(None),
                Ok(Some(status)) => Ok(status),
                Err(canceled) => Err(canceled),
            },
            None => Ok(Ok(())),
        };
        self.finish(result).map(Some)
    }

    /// After successful submission, await the mapping and consume the reports. On
    /// native targets, drive wgpu polling separately. Dropping this future
    /// leaves the copy pending, so a later call can still consume it. As
    /// with [Self::try_readback], the caller must ensure fresh writes.
    pub async fn readback(&mut self) -> Result<Vec<R>, ReadbackError> {
        let result = match self.state.pending()? {
            Some(receiver) => receiver.await,
            None => Ok(Ok(())),
        };
        self.finish(result)
    }

    fn finish(
        &mut self,
        result: Result<Mapped, oneshot::Canceled>,
    ) -> Result<Vec<R>, ReadbackError> {
        self.state = State::Idle;
        if let Err(error) = result.map_err(|_| ReadbackError::Canceled)? {
            self.state = State::Failed(ReadbackError::Map(error.clone()));
            return Err(ReadbackError::Map(error));
        }
        let Some(staging) = &self.staging else {
            return Ok(Vec::new());
        };
        let data = staging.get_mapped_range(..).map_err(|error| {
            self.state = State::Failed(ReadbackError::Range(error.clone()));
            ReadbackError::Range(error)
        })?;
        let reports = data
            .chunks_exact(R::BYTES)
            .enumerate()
            .map(|(m, slot)| {
                (self.decode)(slot).ok_or(ReadbackError::InvalidReport { mesh: m as u32 })
            })
            .collect();
        // Release even on malformed data.
        drop(data);
        staging.unmap();
        reports
    }
}

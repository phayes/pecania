use super::*;

#[cfg(test)]
mod tests;

/// A single global vertex with coordinates agreed by all visible replicas.
/// Owner patch and vertex ID are local to this surface at this revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Midpoint {
    pub surface: u32,
    pub id: u32,
    pub revision: u32,
    pub owner: u32,
    pub copies: u32,
    pub xy: [u32; 2],
}

impl Midpoint {
    pub const WORDS: usize = 10;
}

impl SplitReport {
    /// Pair the result with a sample from the same submission. No vertex
    /// is available for a refusal, an old request or mismatched identity.
    pub fn midpoint(&self, words: &[u32]) -> Option<Midpoint> {
        let Outcome::Applied { midpoint, .. } = self.outcome else {
            return None;
        };
        let (key, data) = words.split_at_checked(4)?;
        let &[id, revision, owner, copies, x, y] = data else {
            return None;
        };
        if key != bytemuck::cast_slice::<SplitRequest, u32>(std::slice::from_ref(&self.request))
            || id != midpoint
            || Some(revision) != self.revision
            || copies == 0
            || owner == INVALID
        {
            return None;
        }
        Some(Midpoint {
            surface: self.request.surface,
            id,
            revision,
            owner,
            copies,
            xy: [x, y],
        })
    }
}

/// A split followed by optional replica lookup on the same allocation.
pub struct WithMidpoints {
    splits: Splits,
    read: support::Pass,
    vertices: wgpu::Buffer,
}

impl Splits {
    /// Record the application-facing vertex samples only when requested.
    pub fn with_midpoints(self) -> WithMidpoints {
        let (read, vertices) = self.lookup(&self.round, &self.reports);
        WithMidpoints {
            splits: self,
            read,
            vertices,
        }
    }

    pub(super) fn lookup(
        &self,
        r: &Round,
        reports: &wgpu::Buffer,
    ) -> (support::Pass, wgpu::Buffer) {
        let vertices = buffer(
            &self.device,
            "published vertices",
            u64::from(self.count.max(1)) * Midpoint::WORDS as u64 * 4,
        );
        let read = Kernel::new(&self.device, &self.program.module, "read_midpoints", None).bind(&[
            (2, &r.input.before.surfaces),
            (7, &r.plans),
            (10, &r.after.reports),
            (11, &r.decisions),
            (12, &r.trial),
            (13, &r.trial_rows),
            (21, reports),
            (22, &vertices),
        ]);
        (read, vertices)
    }
}

impl WithMidpoints {
    pub fn splits(&self) -> &Splits {
        &self.splits
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.vertices, 0, None);
        self.splits.encode(encoder);
        if self.splits.count > 0 {
            self.read.encode(encoder, self.splits.count);
        }
    }

    pub fn reports(&self) -> &wgpu::Buffer {
        self.splits.reports()
    }

    /// One sample slot per request. Check it against the split result
    /// with SplitReport::midpoint or midpoint_matches before consuming.
    pub fn vertices(&self) -> &wgpu::Buffer {
        &self.vertices
    }
}

//! Identify the two prepared inputs to a mesh operation.

/// Ordered operand IDs and the expected snapshot epochs.
public struct PairJob {
    a: u32, b: u32,
    epoch_a: u32, epoch_b: u32,
}

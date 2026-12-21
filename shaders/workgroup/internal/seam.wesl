// Shared between the seam matcher and its validation and cleanup passes.
public const MAX_FAN = 48u;
public const SEAM_TAG = 0x5345414du;

public fn following(c: u32) -> u32 {
    return select(c+1u,c-2u,c%3u == 2u);
}
public fn previous(c: u32) -> u32 {
    return select(c-1u,c+2u,c%3u == 0u);
}

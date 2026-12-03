// =================SHARED PARAM===============
/// Degree used by Panetière and the commitment layer.
pub const N: usize = 2048;
pub const LOG_N: usize = N.trailing_zeros() as usize;
/// Height of the tree
pub const HEIGHT: usize = 5;
/// base of the decomposition: the decomposed poly have coefficients between [-zeta, zeta]
pub const ZETA: u32 = 395;
/// the arity: 2 * zeta + 1
pub const TWO_ZETA_PLUS_ONE: u32 = 791;

// =================HVC PARAM==================
/// HVC modulus, prime and 1 modulo 2N.
pub const HVC_MODULUS: i32 = 557057;
/// (q-1)/2
pub const HVC_MODULUS_OVER_TWO: i32 = 278528;
/// the largest multiple of q that is smaller than 2^32
pub const HVC_SAMPLE_THRESHOLD: u32 = 4294909470;
/// number of ring elements during decomposition
/// require (2 * zeta + 1)^HVC_WIDTH > HVC_MODULUS
pub const HVC_WIDTH: usize = 2;

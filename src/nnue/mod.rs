mod accumulator;
mod feature;
mod threats;
#[cfg_attr(
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
    )),
    path = "inference_scalar.rs"
)]
mod inference;
#[allow(clippy::module_inception)]
mod nnue;

pub(crate) use accumulator::Accumulator;
use feature::{FeatureUpdates, PieceFeature};
use inference::feed_forward;
pub(crate) use nnue::{Evaluation, Nnue};

use crate::{Color, Square, chess::File};

pub fn backend_name() -> &'static str {
    inference::BACKEND_NAME
}

static NET: Network =
    unsafe { std::mem::transmute(*include_bytes!(concat!(env!("OUT_DIR"), "/network.nnue"))) };

const Q0: i16 = 255;
const Q: i32 = 64;
const EVAL_SCALE: i64 = 378;

const KING_BUCKETS: usize = 8;
const KING_LAYOUT: [u8; 32] = [
    0, 0, 1, 2,
    3, 3, 4, 4,
    5, 5, 6, 6,
    5, 5, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];
const PIECE_INPUTS: usize = KING_BUCKETS * 768;
const INPUT: usize = PIECE_INPUTS + 11;
const THREATS: usize = 60_144;
const L1: usize = 512;
const L2: usize = 16;
const L3: usize = 32;
const HEADS: usize = 3;
pub(crate) const OUTPUT_BUCKETS: usize = 8;
const PIECES_PER_BUCKET: usize = 32usize.div_ceil(OUTPUT_BUCKETS);

fn scale_output(output: i32, skip: i32) -> i32 {
    let skip = i64::from(skip) * i64::from(Q.pow(3) / 256);
    let scaled = (i64::from(output) + skip) * EVAL_SCALE;
    (scaled / i64::from(Q.pow(4))) as i32
}

#[inline]
fn king_bucket(king: Square, perspective: Color) -> usize {
    let rank = king.rank().relative_to(perspective) as usize;
    let file = king.file() as usize;
    KING_LAYOUT[4 * rank + file.min(7 - file)] as usize
}

#[inline]
fn refresh_index(king: Square, perspective: Color) -> usize {
    king_bucket(king, perspective) + KING_BUCKETS * usize::from(should_mirror(king))
}

#[inline]
fn should_mirror(sq: Square) -> bool {
    sq.file() as u8 > File::D as u8
}

#[repr(C, align(64))]
struct Network {
    l0w: [[i16; L1]; INPUT],
    threatw: [[i8; L1]; THREATS],
    l0b: [i16; L1],
    l1w: [[[i8; L2 * 4]; L1 / 4]; OUTPUT_BUCKETS],
    l1b: [[i32; L2]; OUTPUT_BUCKETS],
    l2w: [[[i32; L3]; (L2 - 1) * 2]; OUTPUT_BUCKETS],
    l2b: [[i32; L3]; OUTPUT_BUCKETS],
    l3w: [[[i32; HEADS]; L3]; OUTPUT_BUCKETS],
    l3b: [[i32; HEADS]; OUTPUT_BUCKETS],
}

const _: () = assert!(size_of::<Network>() == 37_198_464);

#[repr(align(64))]
struct OutputWeights([[[i32; L3]; HEADS]; OUTPUT_BUCKETS]);

static OUTPUT: OutputWeights = {
    let mut weights = [[[0; L3]; HEADS]; OUTPUT_BUCKETS];
    let mut bucket = 0;
    while bucket < OUTPUT_BUCKETS {
        let mut head = 0;
        while head < HEADS {
            let mut i = 0;
            while i < L3 {
                weights[bucket][head][i] = NET.l3w[bucket][i][head];
                i += 1;
            }
            head += 1;
        }
        bucket += 1;
    }
    OutputWeights(weights)
};

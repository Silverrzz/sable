mod accumulator;
mod feature;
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
const EVAL_SCALE: i64 = 400;

const KING_BUCKETS: usize = 4;
const KING_LAYOUT: [u8; 64] = [
    0, 0, 1, 1, 1, 1, 0, 0,
    2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3,
];
const PIECE_INPUTS: usize = KING_BUCKETS * 768;
const INPUT: usize = PIECE_INPUTS + 11;
const L1: usize = 1536;
const L2: usize = 16;
const L3: usize = 32;
const HEADS: usize = 3;

fn scale_output(output: i32, skip: i32) -> i32 {
    let skip = i64::from(skip) * i64::from(Q.pow(3) / 256);
    let scaled = (i64::from(output) + skip) * EVAL_SCALE;
    (scaled / i64::from(Q.pow(4))) as i32
}

#[inline]
fn king_bucket(king: Square, perspective: Color) -> usize {
    KING_LAYOUT[king as usize ^ (56 * perspective as usize)] as usize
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
    l0b: [i16; L1],
    l1w: [[i8; L2 * 4]; L1 / 4],
    l1b: [i32; L2],
    l2w: [[i32; L3]; (L2 - 1) * 2],
    l2b: [i32; L3],
    l3w: [[i32; HEADS]; L3],
    l3b: [i32; HEADS],
}

const _: () = assert!(size_of::<Network>() == 9_503_104);

#[repr(align(64))]
struct OutputWeights([[i32; L3]; HEADS]);

static OUTPUT: OutputWeights = {
    let mut weights = [[0; L3]; HEADS];
    let mut i = 0;
    while i < L3 {
        let mut head = 0;
        while head < HEADS {
            weights[head][i] = NET.l3w[i][head];
            head += 1;
        }
        i += 1;
    }
    OutputWeights(weights)
};

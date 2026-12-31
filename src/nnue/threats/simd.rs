use std::arch::x86_64::*;

use super::{Bishop, Board, Color, King, Knight, Queen, Rook, Square, chess};

pub(super) struct Endpoints(__m256i);

impl Endpoints {
    pub(super) fn new(board: &Board) -> Self {
        let black = chess::colors(board, Color::Black);
        let kings = chess::pieces(board, King);
        let rooks = chess::pieces(board, Rook);
        let low = chess::pieces(board, Knight) | rooks | kings;
        let mid = chess::pieces(board, Bishop) | rooks;
        let high = chess::pieces(board, Queen) | kings;
        unsafe { Self(_mm256_setr_epi64x(black.0 as i64, low.0 as i64, mid.0 as i64, high.0 as i64)) }
    }

    pub(super) fn at(&self, sq: Square) -> u32 {
        unsafe {
            let shift = _mm256_set1_epi64x(63 - sq as i64);
            let bits = _mm256_sllv_epi64(self.0, shift);
            let piece = _mm256_movemask_pd(_mm256_castsi256_pd(bits)) as u32;
            sq as u32 | (piece << 8)
        }
    }

    #[cfg(all(target_feature = "avx512vbmi2", target_feature = "avx512bw"))]
    pub(super) fn emit<const OUTGOING: bool>(
        &self,
        fixed: u32,
        squares: chess::BitBoard,
        add: bool,
        deltas: &mut super::ThreatDeltas,
    ) {
        const SQUARES: [u8; 64] = {
            let mut squares = [0; 64];
            let mut i = 0;
            while i < 64 {
                squares[i] = i as u8;
                i += 1;
            }
            squares
        };
        let count = squares.len() as usize;
        if count == 0 {
            return;
        }
        let start = deltas.len();
        assert!(count <= 16 && start + count <= deltas.capacity());
        unsafe {
            let [black, low, mid, high]: [u64; 4] = std::mem::transmute(self.0);
            let ids = _mm512_or_si512(
                _mm512_or_si512(_mm512_maskz_set1_epi8(black, 1), _mm512_maskz_set1_epi8(low, 2)),
                _mm512_or_si512(_mm512_maskz_set1_epi8(mid, 4), _mm512_maskz_set1_epi8(high, 8)),
            );
            let indices = _mm512_loadu_si512(SQUARES.as_ptr().cast());
            let pack = |v| _mm512_castsi512_si128(_mm512_maskz_compress_epi8(squares.0, v));
            let other = _mm512_cvtepu16_epi32(_mm256_set_m128i(
                _mm_unpackhi_epi8(pack(indices), pack(ids)),
                _mm_unpacklo_epi8(pack(indices), pack(ids)),
            ));
            let fixed = if OUTGOING { fixed } else { fixed << 16 };
            let base = _mm512_set1_epi32((fixed | if add { super::ADD } else { 0 }) as i32);
            let other = if OUTGOING { _mm512_slli_epi32(other, 16) } else { other };
            let mask = ((1u32 << count) - 1) as u16;
            _mm512_mask_storeu_epi32(deltas.as_mut_ptr().add(start).cast(), mask, _mm512_or_si512(base, other));
            deltas.set_len(start + count);
        }
    }
}

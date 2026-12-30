use std::sync::LazyLock;

use arrayvec::ArrayVec;

use crate::{Board, Color, Piece, Square, chess::{self, BitBoard}};
use Piece::{Bishop, King, Knight, Pawn, Queen, Rook};

use super::{L1, NET, THREATS, accumulator::Perspective, should_mirror};

const TARGETS: [(Piece, &[Piece]); 5] = [
    (Pawn, &[Pawn, Knight, Rook]),
    (Knight, &[Pawn, Knight, Bishop, Rook, Queen]),
    (Bishop, &[Pawn, Knight, Bishop, Rook]),
    (Rook, &[Pawn, Knight, Bishop, Rook]),
    (Queen, &[Pawn, Knight, Bishop, Rook, Queen]),
];

fn attacks(piece: Piece, color: Color, from: Square, occupied: BitBoard) -> BitBoard {
    match piece {
        Pawn => chess::get_pawn_attacks(from, color),
        Knight => chess::get_knight_moves(from),
        Bishop => chess::get_bishop_moves(from, occupied),
        Rook => chess::get_rook_moves(from, occupied),
        Queen => chess::get_queen_moves(from, occupied),
        King => BitBoard::EMPTY,
    }
}

struct Threats {
    base: [[[Option<usize>; 2]; 12]; 12],
    offset: [[usize; 64]; 12],
    pseudo: [[u64; 64]; 12],
}

static TABLE: LazyLock<Threats> = LazyLock::new(|| {
    let mut table = Threats {
        base: [[[None; 2]; 12]; 12],
        offset: [[0; 64]; 12],
        pseudo: [[0; 64]; 12],
    };
    let mut next = 0;
    for side in [Color::White, Color::Black] {
        for (piece, targets) in TARGETS {
            let attacker = side as usize * 6 + piece as usize;
            let mut count = 0;
            for from in 0..64 {
                if piece == Pawn && !(8..56).contains(&from) {
                    continue;
                }
                let mask = attacks(piece, side, Square::index(from), BitBoard::EMPTY);
                table.offset[attacker][from] = count;
                table.pseudo[attacker][from] = mask.0;
                count += mask.len() as usize;
            }
            for color in [Color::White, Color::Black] {
                for &target in targets {
                    let victim = color as usize * 6 + target as usize;
                    let symmetric = piece == target && (piece != Pawn || side != color);
                    table.base[attacker][victim] = [Some(next), (!symmetric).then_some(next)];
                    next += count;
                }
            }
        }
    }
    assert_eq!(next, THREATS);
    table
});

type ThreatIndices = ArrayVec<usize, { 64 * 8 }>;

fn collect_indices(board: &Board, occupied: BitBoard, indices: &mut [ThreatIndices; 2]) {
    let table = &*TABLE;
    let flips = [Color::White, Color::Black].map(|pov| {
        let mirror = should_mirror(chess::king(board, pov));
        pov as usize * 56 ^ usize::from(mirror) * 7
    });
    for from in occupied {
        let piece = chess::piece_on(board, from).unwrap();
        let side = chess::color_on(board, from).unwrap();
        for to in attacks(piece, side, from, occupied) & occupied {
            let target = chess::piece_on(board, to).unwrap();
            let color = chess::color_on(board, to).unwrap();
            for pov in [Color::White, Color::Black] {
                let attacker = usize::from(side != pov) * 6 + piece as usize;
                let victim = usize::from(color != pov) * 6 + target as usize;
                let from = from as usize ^ flips[pov as usize];
                let to = to as usize ^ flips[pov as usize];
                let Some(base) = table.base[attacker][victim][usize::from(from < to)] else {
                    continue;
                };
                let below = table.pseudo[attacker][from] & ((1u64 << to) - 1);
                let index = base + table.offset[attacker][from] + below.count_ones() as usize;
                indices[pov as usize].push(index);
            }
        }
    }
}

fn accumulate(values: &mut [i16; L1], indices: &[usize]) {
    const BLOCK: usize = 128;
    const { assert!(L1.is_multiple_of(BLOCK)) };
    for (i, block) in values.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
        let mut sums = [0i16; BLOCK];
        for &index in indices {
            let weights = &NET.threatw[index].as_chunks::<BLOCK>().0[i];
            for j in 0..BLOCK {
                sums[j] = sums[j].wrapping_add(i16::from(weights[j]));
            }
        }
        *block = sums;
    }
}

pub(super) fn refresh(board: &Board, occupied: BitBoard, values: &mut [Perspective; 2]) {
    let mut indices = [ThreatIndices::new(), ThreatIndices::new()];
    collect_indices(board, occupied, &mut indices);
    for (values, indices) in values.iter_mut().zip(&indices) {
        accumulate(&mut values.threats, indices);
    }
}

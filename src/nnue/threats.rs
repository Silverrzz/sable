use std::sync::LazyLock;

use arrayvec::ArrayVec;

use crate::{Board, Color, Piece, Square, chess::{self, BitBoard}};
use Piece::{Bishop, King, Knight, Pawn, Queen, Rook};

use super::{FeatureUpdates, L1, NET, PieceFeature, THREATS, should_mirror};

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

const EXCLUDED: u16 = u16::MAX;
const _: () = assert!(THREATS <= EXCLUDED as usize);

struct Threats {
    base: [[[u16; 2]; 12]; 12],
    offset: [[u16; 64]; 12],
    pseudo: [[u64; 64]; 12],
}

static TABLE: LazyLock<Threats> = LazyLock::new(|| {
    let mut table = Threats {
        base: [[[EXCLUDED; 2]; 12]; 12],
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
                count += mask.len() as u16;
            }
            for color in [Color::White, Color::Black] {
                for &target in targets {
                    let victim = color as usize * 6 + target as usize;
                    let symmetric = piece == target && (piece != Pawn || side != color);
                    table.base[attacker][victim] = [next, if symmetric { EXCLUDED } else { next }];
                    next += count;
                }
            }
        }
    }
    assert_eq!(usize::from(next), THREATS);
    table
});

type ThreatIndices = ArrayVec<usize, { 64 * 8 }>;

#[derive(Debug, Clone)]
pub(super) struct ThreatDelta {
    attacker: PieceFeature,
    target: PieceFeature,
    add: bool,
}

const MAX_DELTAS_PER_PIECE: usize = 36;
const MAX_DELTAS: usize = 4 * MAX_DELTAS_PER_PIECE;
pub(super) type ThreatDeltas = ArrayVec<ThreatDelta, MAX_DELTAS>;

fn feature(board: &Board, sq: Square) -> PieceFeature {
    PieceFeature::new(chess::piece_on(board, sq).unwrap(), chess::color_on(board, sq).unwrap(), sq)
}

fn flip(board: &Board, pov: Color) -> usize {
    let mirror = should_mirror(chess::king(board, pov));
    pov as usize * 56 ^ usize::from(mirror) * 7
}

impl Threats {
    fn index(&self, attacker: PieceFeature, target: PieceFeature, pov: Color, flip: usize) -> Option<usize> {
        let from = attacker.sq as usize ^ flip;
        let to = target.sq as usize ^ flip;
        let attacker = usize::from(attacker.color != pov) * 6 + attacker.piece as usize;
        let victim = usize::from(target.color != pov) * 6 + target.piece as usize;
        let base = self.base[attacker][victim][usize::from(from < to)];
        if base == EXCLUDED {
            return None;
        }
        let below = self.pseudo[attacker][from] & ((1u64 << to) - 1);
        Some(usize::from(base + self.offset[attacker][from]) + below.count_ones() as usize)
    }
}

fn collect_square(
    board: &Board,
    occupied: BitBoard,
    sq: Square,
    old: Option<PieceFeature>,
    new: Option<PieceFeature>,
    deltas: &mut ThreatDeltas,
) {
    for (piece, add) in [(old, false), (new, true)] {
        let Some(attacker) = piece else { continue };
        for to in attacks(attacker.piece, attacker.color, sq, occupied) & occupied {
            deltas.push(ThreatDelta { attacker, target: feature(board, to), add });
        }
    }

    let diagonal = chess::get_bishop_moves(sq, occupied) & occupied;
    let straight = chess::get_rook_moves(sq, occupied) & occupied;
    let queens = chess::pieces(board, Queen);
    let sliders = diagonal & (chess::pieces(board, Bishop) | queens)
        | straight & (chess::pieces(board, Rook) | queens);
    let knights = chess::get_knight_moves(sq) & chess::pieces(board, Knight);
    let white = chess::get_pawn_attacks(sq, Color::Black) & chess::colored_pieces(board, Color::White, Pawn);
    let black = chess::get_pawn_attacks(sq, Color::White) & chess::colored_pieces(board, Color::Black, Pawn);
    for from in (sliders | knights | white | black) & occupied {
        let attacker = feature(board, from);
        if let Some(target) = old {
            deltas.push(ThreatDelta { attacker, target, add: false });
        }
        if let Some(target) = new {
            deltas.push(ThreatDelta { attacker, target, add: true });
        }
        if sliders.has(from) && (old.is_none() || new.is_none()) {
            let beyond = ((diagonal | straight) & chess::line_squares(from, sq)) - from.bitboard();
            if let Some(to) = beyond.next_square() {
                deltas.push(ThreatDelta { attacker, target: feature(board, to), add: old.is_some() });
            }
        }
    }
}

fn accumulate(values: &mut [i16; L1], parent: Option<&[i16; L1]>, adds: &[usize], subs: &[usize]) {
    const BLOCK: usize = 128;
    const { assert!(L1.is_multiple_of(BLOCK)) };
    for (i, block) in values.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
        let mut sums = parent.map_or([0i16; BLOCK], |prev| prev.as_chunks::<BLOCK>().0[i]);
        for &index in adds {
            let weights = &NET.threatw[index].as_chunks::<BLOCK>().0[i];
            for j in 0..BLOCK {
                sums[j] = sums[j].wrapping_add(i16::from(weights[j]));
            }
        }
        for &index in subs {
            let weights = &NET.threatw[index].as_chunks::<BLOCK>().0[i];
            for j in 0..BLOCK {
                sums[j] = sums[j].wrapping_sub(i16::from(weights[j]));
            }
        }
        *block = sums;
    }
}

pub(super) fn refresh(board: &Board, occupied: BitBoard, pov: Color, values: &mut [i16; L1]) {
    let table = &*TABLE;
    let flip = flip(board, pov);
    let mut indices = ThreatIndices::new();
    for from in occupied {
        let attacker = feature(board, from);
        for to in attacks(attacker.piece, attacker.color, from, occupied) & occupied {
            if let Some(index) = table.index(attacker, feature(board, to), pov, flip) {
                indices.push(index);
            }
        }
    }
    accumulate(values, None, &indices, &[]);
}

pub(super) fn collect(
    board: &Board,
    next: &Board,
    updates: FeatureUpdates,
    deltas: &mut ThreatDeltas,
) {
    deltas.clear();
    let mut occupied = chess::occupied(board);
    let moved = updates.sub.unwrap();
    occupied -= moved.sq.bitboard();
    collect_square(board, occupied, moved.sq, Some(moved), None, deltas);

    let placed = updates.add.unwrap();
    if let Some(removed) = updates.sub2 {
        occupied -= removed.sq.bitboard();
        if removed.sq == placed.sq && updates.add2.is_none() {
            collect_square(next, occupied, placed.sq, Some(removed), Some(placed), deltas);
            return;
        }
        collect_square(board, occupied, removed.sq, Some(removed), None, deltas);
    }
    if let Some(rook) = updates.add2 {
        collect_square(next, occupied, rook.sq, None, Some(rook), deltas);
        occupied |= rook.sq.bitboard();
    }
    collect_square(next, occupied, placed.sq, None, Some(placed), deltas);
}

pub(super) fn update(
    board: &Board,
    pov: Color,
    deltas: &[ThreatDelta],
    parent: &[i16; L1],
    values: &mut [i16; L1],
) {
    let table = &*TABLE;
    let flip = flip(board, pov);
    let mut adds = ArrayVec::<usize, MAX_DELTAS>::new();
    let mut subs = ArrayVec::<usize, MAX_DELTAS>::new();
    for delta in deltas {
        if let Some(index) = table.index(delta.attacker, delta.target, pov, flip) {
            if delta.add {
                adds.push(index);
            } else {
                subs.push(index);
            }
        }
    }
    accumulate(values, Some(parent), &adds, &subs);
}

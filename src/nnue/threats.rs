use std::sync::LazyLock;

use arrayvec::ArrayVec;

use crate::{Board, Color, Piece, Square, chess::{self, BitBoard}};
use Piece::{Bishop, King, Knight, Pawn, Queen, Rook};

use super::{FeatureUpdates, L1, PieceFeature, THREATS, inference::accumulate_threats, should_mirror};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod simd;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use simd::Endpoints;

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
struct Endpoints<'a>(&'a Board);

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
impl<'a> Endpoints<'a> {
    fn new(board: &'a Board) -> Self {
        Self(board)
    }

    fn at(&self, sq: Square) -> u32 {
        endpoint(feature(self.0, sq))
    }
}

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
            let attacker = piece as usize * 2 + side as usize;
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
                    let victim = target as usize * 2 + color as usize;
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

#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
pub(super) struct ThreatDelta(u32);

const ADD: u32 = 1 << 31;

fn endpoint(piece: PieceFeature) -> u32 {
    piece.sq as u32 | ((piece.piece as u32 * 2 + piece.color as u32) << 8)
}

impl ThreatDelta {
    fn new(attacker: u32, target: u32, add: bool) -> Self {
        Self(attacker | (target << 16) | if add { ADD } else { 0 })
    }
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
    fn index(&self, delta: ThreatDelta, pov: Color, flip: usize) -> Option<usize> {
        let [from, attacker, to, victim] = delta.0.to_le_bytes();
        let from = from as usize ^ flip;
        let to = to as usize ^ flip;
        let attacker = attacker as usize ^ pov as usize;
        let victim = (victim & 0x7f) as usize ^ pov as usize;
        let base = self.base[attacker][victim][usize::from(from < to)];
        if base == EXCLUDED {
            return None;
        }
        let below = self.pseudo[attacker][from] & ((1u64 << to) - 1);
        Some(usize::from(base + self.offset[attacker][from]) + below.count_ones() as usize)
    }
}

fn emit<const OUTGOING: bool>(
    pieces: &Endpoints,
    fixed: PieceFeature,
    squares: BitBoard,
    add: bool,
    deltas: &mut ThreatDeltas,
) {
    let fixed = endpoint(fixed);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "avx512vbmi2", target_feature = "avx512bw"))]
    if squares.len() <= 16 {
        pieces.emit::<OUTGOING>(fixed, squares, add, deltas);
        return;
    }
    for sq in squares {
        let other = pieces.at(sq);
        deltas.push(if OUTGOING {
            ThreatDelta::new(fixed, other, add)
        } else {
            ThreatDelta::new(other, fixed, add)
        });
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
    let pieces = Endpoints::new(board);
    for (piece, add) in [(old, false), (new, true)] {
        let Some(attacker) = piece else { continue };
        let attacked = attacks(attacker.piece, attacker.color, sq, occupied) & occupied;
        emit::<true>(&pieces, attacker, attacked, add, deltas);
    }

    let diagonal = chess::get_bishop_moves(sq, occupied) & occupied;
    let straight = chess::get_rook_moves(sq, occupied) & occupied;
    let queens = chess::pieces(board, Queen);
    let sliders = diagonal & (chess::pieces(board, Bishop) | queens)
        | straight & (chess::pieces(board, Rook) | queens);
    let knights = chess::get_knight_moves(sq) & chess::pieces(board, Knight);
    let white = chess::get_pawn_attacks(sq, Color::Black) & chess::colored_pieces(board, Color::White, Pawn);
    let black = chess::get_pawn_attacks(sq, Color::White) & chess::colored_pieces(board, Color::Black, Pawn);
    let attackers = (sliders | knights | white | black) & occupied;
    if let Some(target) = old {
        emit::<false>(&pieces, target, attackers, false, deltas);
    }
    if let Some(target) = new {
        emit::<false>(&pieces, target, attackers, true, deltas);
    }
    if old.is_none() || new.is_none() {
        for from in sliders {
            let beyond = ((diagonal | straight) & chess::line_squares(from, sq)) - from.bitboard();
            if let Some(to) = beyond.next_square() {
                deltas.push(ThreatDelta::new(pieces.at(from), pieces.at(to), old.is_some()));
            }
        }
    }
}

pub(super) fn refresh(board: &Board, occupied: BitBoard, pov: Color, values: &mut [i16; L1]) {
    let table = &*TABLE;
    let flip = flip(board, pov);
    let mut indices = ThreatIndices::new();
    for from in occupied {
        let attacker = feature(board, from);
        for to in attacks(attacker.piece, attacker.color, from, occupied) & occupied {
            let delta = ThreatDelta::new(endpoint(attacker), endpoint(feature(board, to)), true);
            if let Some(index) = table.index(delta, pov, flip) {
                indices.push(index);
            }
        }
    }
    accumulate_threats(values, None, &indices, &[]);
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
    for &delta in deltas {
        if let Some(index) = table.index(delta, pov, flip) {
            if delta.0 & ADD != 0 {
                adds.push(index);
            } else {
                subs.push(index);
            }
        }
    }
    accumulate_threats(values, Some(parent), &adds, &subs);
}

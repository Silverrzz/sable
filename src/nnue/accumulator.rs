use arrayvec::ArrayVec;

use crate::{
    Board, Color, Piece, Square,
    chess::{self, BitBoard},
    evaluation::PieceContribution,
    pieces::ALL_PIECES,
};

use super::{
    FeatureUpdates, HEADS, INPUT, L1, NET, PIECES_PER_BUCKET, PIECE_INPUTS, PieceFeature, feed_forward,
    threats,
};

#[derive(Clone, Copy)]
pub(super) struct FinnyEntry {
    values: [i16; L1],
    pieces: [[BitBoard; 6]; 2],
}

impl Default for FinnyEntry {
    fn default() -> Self {
        Self { values: NET.l0b, pieces: [[BitBoard::EMPTY; 6]; 2] }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Perspective {
    pub psq: [i16; L1],
    pub threats: [i16; L1],
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ThreatState {
    Ready,
    Pending,
    Refresh,
}

#[derive(Debug, Clone)]
pub struct Accumulator {
    values: [Perspective; 2],
    threat_deltas: threats::ThreatDeltas,
    pub(super) threat_state: [ThreatState; 2],
    pub needs_refresh: [bool; 2],
    pub dirty: [bool; 2],
    pub updates: FeatureUpdates,
}

impl Accumulator {
    pub fn from_board(board: &Board) -> Self {
        let mut accumulator = Self::default();
        for perspective in [Color::White, Color::Black] {
            accumulator.refresh(board, perspective, &mut FinnyEntry::default());
        }
        accumulator.refresh_threats(board, chess::occupied(board));
        accumulator
    }

    #[inline]
    pub fn eval(&self, board: &Board) -> i32 {
        self.heads(board)[1]
    }

    #[inline]
    pub fn heads(&self, board: &Board) -> [i32; HEADS] {
        self.heads_for_bucket(board, Self::output_bucket(board))
    }

    #[inline]
    pub(crate) fn output_bucket(board: &Board) -> usize {
        (chess::occupied(board).len() as usize - 2) / PIECES_PER_BUCKET
    }

    pub(super) fn refresh_threats(&mut self, board: &Board, occupied: BitBoard) {
        for pov in [Color::White, Color::Black] {
            self.refresh_threats_for(board, occupied, pov);
        }
    }

    pub(super) fn refresh_threats_for(&mut self, board: &Board, occupied: BitBoard, pov: Color) {
        threats::refresh(board, occupied, pov, &mut self.values[pov as usize].threats);
        self.threat_state[pov as usize] = ThreatState::Ready;
    }

    pub(super) fn collect_threats(&mut self, board: &Board, next: &Board, updates: FeatureUpdates) {
        threats::collect(board, next, updates, &mut self.threat_deltas);
        self.threat_state = [ThreatState::Pending; 2];
    }

    pub(super) fn update_threats(&mut self, parent: &Self, board: &Board, pov: Color) {
        threats::update(
            board,
            pov,
            &self.threat_deltas,
            &parent.values[pov as usize].threats,
            &mut self.values[pov as usize].threats,
        );
        self.threat_state[pov as usize] = ThreatState::Ready;
    }

    #[inline]
    pub(crate) fn heads_for_bucket(&self, board: &Board, bucket: usize) -> [i32; HEADS] {
        let hmc = usize::from(chess::halfmove_clock(board)).min(100);
        let clock = if hmc <= 5 { 0 } else { hmc.div_ceil(10) };
        let weights = &NET.l0w[PIECE_INPUTS + clock];
        let stm = chess::side_to_move(board);
        const LIMIT: i32 = -crate::evaluation::LOSS_SCORE - crate::search::MAX_ORDERING_PLY as i32 - 1;
        feed_forward(&self.values[stm as usize], &self.values[!stm as usize], weights, bucket)
            .map(|score| score.clamp(-LIMIT, LIMIT))
    }

    pub(crate) fn piece_contributions(&self, board: &Board, base_score: i32) -> Vec<PieceContribution> {
        let sign = match chess::side_to_move(board) {
            Color::White => 1,
            Color::Black => -1,
        };
        let non_kings = chess::occupied(board).len() as usize - 2;
        let mut contributions = Vec::new();
        for color in [Color::White, Color::Black] {
            for piece in ALL_PIECES {
                if piece == Piece::King {
                    continue;
                }
                for square in chess::colored_pieces(board, color, piece) {
                    let mut removed = self.clone();
                    let feature = PieceFeature::new(piece, color, square);
                    for perspective in [Color::White, Color::Black] {
                        let index = feature.to_index(chess::king(board, perspective), perspective);
                        let values = &mut removed.values[perspective as usize].psq;
                        for (value, &weight) in values.iter_mut().zip(&NET.l0w[index]) {
                            *value = value.wrapping_sub(weight);
                        }
                    }
                    let bucket = (non_kings - 1) / PIECES_PER_BUCKET;
                    let occupied = chess::occupied(board) - square.bitboard();
                    removed.refresh_threats(board, occupied);
                    contributions.push(PieceContribution {
                        square,
                        piece,
                        color,
                        score_white_cp: (base_score - removed.heads_for_bucket(board, bucket)[1]) * sign,
                    });
                }
            }
        }
        contributions
    }

    #[inline]
    pub fn update(&mut self, prev: &Accumulator, king: Square, perspective: Color) {
        let values = &mut self.values[perspective as usize].psq;
        let weights = &NET.l0w;
        let previous = &prev.values[perspective as usize].psq;
        let updates = prev.updates;
        let index = |feature: PieceFeature| feature.to_index(king, perspective);

        match (updates.add, updates.add2, updates.sub, updates.sub2) {
            (Some(add), None, Some(sub), None) => {
                acc_add_sub(previous, values, weights, index(add), index(sub));
            }
            (Some(add), None, Some(sub), Some(sub2)) => {
                acc_add_sub2(
                    previous,
                    values,
                    weights,
                    index(add),
                    index(sub),
                    index(sub2),
                );
            }
            (Some(add), Some(add2), Some(sub), Some(sub2)) => acc_add2_sub2(
                previous,
                values,
                weights,
                index(add),
                index(add2),
                index(sub),
                index(sub2),
            ),
            _ => unreachable!("Invalid accumulator updates"),
        }

        self.dirty[perspective as usize] = false;
    }

    pub(super) fn refresh(&mut self, board: &Board, perspective: Color, entry: &mut FinnyEntry) {
        let king = chess::king(board, perspective);
        let mut adds = ArrayVec::<_, 64>::new();
        let mut subs = ArrayVec::<_, 64>::new();

        for color in [Color::White, Color::Black] {
            for piece in ALL_PIECES {
                let previous = &mut entry.pieces[color as usize][piece as usize];
                let current = chess::colored_pieces(board, color, piece);
                let weights = |sq| &NET.l0w[PieceFeature::new(piece, color, sq).to_index(king, perspective)];
                for sq in current - *previous {
                    adds.push(weights(sq));
                }
                for sq in *previous - current {
                    subs.push(weights(sq));
                }
                *previous = current;
            }
        }

        const BLOCK: usize = 128;
        const { assert!(L1.is_multiple_of(BLOCK)) };
        for (i, block) in entry.values.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let mut sums = *block;
            for weights in &adds {
                let delta = &weights.as_chunks::<BLOCK>().0[i];
                for j in 0..BLOCK {
                    sums[j] = sums[j].wrapping_add(delta[j]);
                }
            }
            for weights in &subs {
                let delta = &weights.as_chunks::<BLOCK>().0[i];
                for j in 0..BLOCK {
                    sums[j] = sums[j].wrapping_sub(delta[j]);
                }
            }
            *block = sums;
        }

        self.values[perspective as usize].psq = entry.values;
        self.dirty[perspective as usize] = false;
        self.needs_refresh[perspective as usize] = false;
    }
}

impl Default for Accumulator {
    #[inline]
    fn default() -> Self {
        Self {
            values: std::array::from_fn(|_| Perspective { psq: NET.l0b, threats: [0; L1] }),
            threat_deltas: threats::ThreatDeltas::new(),
            threat_state: [ThreatState::Refresh; 2],
            dirty: [false; 2],
            needs_refresh: [false; 2],
            updates: FeatureUpdates::default(),
        }
    }
}

pub fn acc_add_sub(
    src: &[i16; L1],
    dst: &mut [i16; L1],
    weights: &[[i16; L1]; INPUT],
    add: usize,
    sub: usize,
) {
    let add: &[i16; L1] = &weights[add];
    let sub: &[i16; L1] = &weights[sub];

    for i in 0..L1 {
        dst[i] = src[i].wrapping_add(add[i]).wrapping_sub(sub[i]);
    }
}

pub fn acc_add_sub2(
    src: &[i16; L1],
    dst: &mut [i16; L1],
    weights: &[[i16; L1]; INPUT],
    add: usize,
    sub1: usize,
    sub2: usize,
) {
    let add: &[i16; L1] = &weights[add];
    let sub1: &[i16; L1] = &weights[sub1];
    let sub2: &[i16; L1] = &weights[sub2];

    for i in 0..L1 {
        dst[i] = src[i].wrapping_add(add[i]).wrapping_sub(sub1[i]).wrapping_sub(sub2[i]);
    }
}

pub fn acc_add2_sub2(
    src: &[i16; L1],
    dst: &mut [i16; L1],
    weights: &[[i16; L1]; INPUT],
    add1: usize,
    add2: usize,
    sub1: usize,
    sub2: usize,
) {
    let add1: &[i16; L1] = &weights[add1];
    let add2: &[i16; L1] = &weights[add2];
    let sub1: &[i16; L1] = &weights[sub1];
    let sub2: &[i16; L1] = &weights[sub2];

    for i in 0..L1 {
        dst[i] = src[i]
            .wrapping_add(add1[i])
            .wrapping_add(add2[i])
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i]);
    }
}

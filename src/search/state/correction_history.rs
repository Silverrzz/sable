use crate::{Board, Color, Move, Piece, evaluation::LOSS_SCORE};

use super::{
    move_context::{ContextMove, MoveContext},
    transposition::{Bound, is_mate_score},
};
use crate::search::{
    constants::*,
    moves::board_moves::{en_passant_target, is_en_passant},
};

const CORRECTION_CONTINUATION_SIZE: usize = 2 * 6 * 64;
const CORRECTION_UPDATE_SCALE_DIVISOR: i32 = 128;
const PAIRED_CONTINUATION_SIZE: usize = 2 * 6 * 64 * 6 * 64;
const MAX_CONTINUATION_CORRECTION: i32 = 1024;

#[derive(Clone, Debug)]
pub(in crate::search) struct CorrectionHistory {
    pawn: Vec<i32>,
    minor: Vec<i32>,
    non_pawn_white: Vec<i32>,
    non_pawn_black: Vec<i32>,
    continuation_previous: Vec<i32>,
    continuation_same_side: Vec<i32>,
    continuation: Vec<i16>,
}

impl Default for CorrectionHistory {
    fn default() -> Self {
        Self {
            pawn: vec![0; 2 * CORRECTION_HISTORY_BUCKETS],
            minor: vec![0; 2 * CORRECTION_HISTORY_BUCKETS],
            non_pawn_white: vec![0; 2 * CORRECTION_HISTORY_BUCKETS],
            non_pawn_black: vec![0; 2 * CORRECTION_HISTORY_BUCKETS],
            continuation_previous: vec![0; CORRECTION_CONTINUATION_SIZE],
            continuation_same_side: vec![0; CORRECTION_CONTINUATION_SIZE],
            continuation: vec![0; PAIRED_CONTINUATION_SIZE],
        }
    }
}

impl CorrectionHistory {
    pub(in crate::search) fn decay(&mut self) {
        decay_correction_table(&mut self.pawn);
        decay_correction_table(&mut self.minor);
        decay_correction_table(&mut self.non_pawn_white);
        decay_correction_table(&mut self.non_pawn_black);
        decay_correction_table(&mut self.continuation_previous);
        decay_correction_table(&mut self.continuation_same_side);
    }

    pub(in crate::search) fn corrected_eval(
        &self,
        board: &Board,
        raw_eval: i32,
        move_context: MoveContext,
    ) -> i32 {
        let corrected = raw_eval.saturating_add(self.correction(board, move_context));
        corrected.clamp(
            LOSS_SCORE + MATE_PRUNING_GUARD,
            -LOSS_SCORE - MATE_PRUNING_GUARD,
        )
    }

    pub(in crate::search) fn update(
        &mut self,
        board: &Board,
        move_context: MoveContext,
        raw_eval: i32,
        score: i32,
        depth: u32,
    ) {
        if let Some(index) =
            paired_continuation_index(crate::chess::side_to_move(board), move_context)
        {
            let diff =
                i64::from(score) - i64::from(self.corrected_eval(board, raw_eval, move_context));
            update_continuation_correction(&mut self.continuation[index], depth, diff);
        }
        let target = score.saturating_sub(raw_eval).clamp(
            -MAX_CORRECTION_HISTORY_SCORE(),
            MAX_CORRECTION_HISTORY_SCORE(),
        );
        let weight = correction_history_weight(depth);
        let side = crate::chess::side_to_move(board) as usize;

        update_correction_value(
            &mut self.pawn[pawn_correction_index(board, side)],
            target,
            scaled_update_weight(weight, CORRECTION_HISTORY_PAWN_UPDATE_SCALE()),
        );
        update_correction_value(
            &mut self.minor[minor_correction_index(board, side)],
            target,
            scaled_update_weight(weight, CORRECTION_HISTORY_MINOR_UPDATE_SCALE()),
        );
        update_correction_value(
            &mut self.non_pawn_white[non_pawn_correction_index(board, side, Color::White)],
            target,
            scaled_update_weight(weight, CORRECTION_HISTORY_NON_PAWN_UPDATE_SCALE()),
        );
        update_correction_value(
            &mut self.non_pawn_black[non_pawn_correction_index(board, side, Color::Black)],
            target,
            scaled_update_weight(weight, CORRECTION_HISTORY_NON_PAWN_UPDATE_SCALE()),
        );
        if let Some(previous) = move_context.previous {
            update_correction_value(
                &mut self.continuation_previous[continuation_correction_index(side, previous)],
                target,
                scaled_update_weight(weight, CORRECTION_HISTORY_PREVIOUS_UPDATE_SCALE()),
            );
        }
        if let Some(previous_same_side) = move_context.previous_same_side {
            update_correction_value(
                &mut self.continuation_same_side
                    [continuation_correction_index(side, previous_same_side)],
                target,
                scaled_update_weight(weight, CORRECTION_HISTORY_SAME_SIDE_UPDATE_SCALE()),
            );
        }
    }

    pub(in crate::search) fn correction(&self, board: &Board, move_context: MoveContext) -> i32 {
        let side = crate::chess::side_to_move(board) as usize;
        let mut sum = 0_i32;
        let mut weight_sum = 0_i32;
        add_weighted_correction(
            &mut sum,
            &mut weight_sum,
            self.pawn[pawn_correction_index(board, side)],
            CORRECTION_HISTORY_PAWN_WEIGHT,
        );
        add_weighted_correction(
            &mut sum,
            &mut weight_sum,
            self.minor[minor_correction_index(board, side)],
            CORRECTION_HISTORY_MINOR_WEIGHT(),
        );
        add_weighted_correction(
            &mut sum,
            &mut weight_sum,
            self.non_pawn_white[non_pawn_correction_index(board, side, Color::White)],
            CORRECTION_HISTORY_NON_PAWN_WEIGHT(),
        );
        add_weighted_correction(
            &mut sum,
            &mut weight_sum,
            self.non_pawn_black[non_pawn_correction_index(board, side, Color::Black)],
            CORRECTION_HISTORY_NON_PAWN_WEIGHT(),
        );
        if let Some(previous) = move_context.previous {
            add_weighted_correction(
                &mut sum,
                &mut weight_sum,
                self.continuation_previous[continuation_correction_index(side, previous)],
                CORRECTION_HISTORY_PREVIOUS_WEIGHT(),
            );
        }
        if let Some(previous_same_side) = move_context.previous_same_side {
            add_weighted_correction(
                &mut sum,
                &mut weight_sum,
                self.continuation_same_side
                    [continuation_correction_index(side, previous_same_side)],
                CORRECTION_HISTORY_SAME_SIDE_WEIGHT(),
            );
        }
        let correction = if weight_sum == 0 { 0 } else { sum / weight_sum };
        let continuation =
            paired_continuation_index(crate::chess::side_to_move(board), move_context)
                .map_or(0, |index| i32::from(self.continuation[index]));
        correction + CONTINUATION_CORRECTION_WEIGHT() * continuation / MAX_CONTINUATION_CORRECTION
    }
}

#[inline]
fn paired_continuation_index(side: Color, context: MoveContext) -> Option<usize> {
    let previous = context.previous_same_side?;
    let current = context.previous?;
    Some(
        (continuation_correction_index(side as usize, previous) * 6 + current.piece as usize) * 64
            + current.mv.to as usize,
    )
}

#[inline]
fn update_continuation_correction(entry: &mut i16, depth: u32, diff: i64) {
    let bonus = (diff * i64::from(depth) * CONTINUATION_CORRECTION_BONUS_SCALE()
        / i64::from(MAX_CONTINUATION_CORRECTION))
    .clamp(
        -i64::from(MAX_CONTINUATION_CORRECTION / 4),
        i64::from(MAX_CONTINUATION_CORRECTION / 4),
    ) as i32;
    let decay = i32::from(*entry) * bonus.abs() / MAX_CONTINUATION_CORRECTION;
    *entry += (bonus - decay) as i16;
}

pub(in crate::search) fn should_update_correction_history(
    board: &Board,
    best_move: Option<Move>,
    bound: Bound,
    corrected_eval: i32,
    score: i32,
) -> bool {
    let quiet_best_move = best_move.is_some_and(|mv| is_quiet_correction_move(board, mv));
    !is_mate_score(score)
        && quiet_best_move
        && match bound {
            Bound::Exact => true,
            Bound::Lower => score > corrected_eval,
            Bound::Upper => score < corrected_eval,
        }
}

pub(in crate::search) fn is_quiet_correction_move(board: &Board, mv: Move) -> bool {
    let moving_piece = crate::chess::piece_on(board, mv.from).unwrap_or(Piece::Pawn);
    mv.promotion.is_none()
        && crate::chess::piece_on(board, mv.to).is_none()
        && !is_en_passant(
            moving_piece,
            mv,
            en_passant_target(board, crate::chess::side_to_move(board)),
        )
}

pub(in crate::search) fn correction_history_weight(depth: u32) -> i32 {
    let depth = depth.min(16) as i32 + 1;
    depth.saturating_mul(depth)
}

pub(in crate::search) fn scaled_update_weight(weight: i32, scale: i32) -> i32 {
    weight.saturating_mul(scale) / CORRECTION_UPDATE_SCALE_DIVISOR
}

pub(in crate::search) fn update_correction_value(value: &mut i32, target: i32, weight: i32) {
    let delta = target.saturating_sub(*value);
    *value = (*value)
        .saturating_add(delta.saturating_mul(weight) / CORRECTION_HISTORY_UPDATE_DIVISOR)
        .clamp(
            -MAX_CORRECTION_HISTORY_SCORE(),
            MAX_CORRECTION_HISTORY_SCORE(),
        );
}

pub(in crate::search) fn decay_correction_table(values: &mut [i32]) {
    for value in values {
        *value /= 2;
    }
}

pub(in crate::search) fn add_weighted_correction(
    sum: &mut i32,
    weight_sum: &mut i32,
    value: i32,
    weight: i32,
) {
    *sum = sum.saturating_add(value.saturating_mul(weight));
    *weight_sum = weight_sum.saturating_add(weight);
}

pub(in crate::search) fn pawn_correction_index(board: &Board, side: usize) -> usize {
    correction_index(side, pawn_correction_key(board))
}

pub(in crate::search) fn minor_correction_index(board: &Board, side: usize) -> usize {
    correction_index(side, minor_correction_key(board))
}

pub(in crate::search) fn non_pawn_correction_index(
    board: &Board,
    side: usize,
    color: Color,
) -> usize {
    correction_index(side, non_pawn_correction_key(board, color))
}

pub(in crate::search) fn continuation_correction_index(
    side: usize,
    previous: ContextMove,
) -> usize {
    ((side * 6) + previous.piece as usize) * 64 + previous.mv.to as usize
}

pub(in crate::search) fn correction_index(side: usize, key: u64) -> usize {
    side * CORRECTION_HISTORY_BUCKETS + (key as usize & (CORRECTION_HISTORY_BUCKETS - 1))
}

pub(in crate::search) fn pawn_correction_key(board: &Board) -> u64 {
    let white = colored_piece_bits(board, Color::White, Piece::Pawn);
    let black = colored_piece_bits(board, Color::Black, Piece::Pawn);
    mix_correction_key(white ^ black.rotate_left(1))
}

pub(in crate::search) fn minor_correction_key(board: &Board) -> u64 {
    let white = colored_piece_bits(board, Color::White, Piece::Knight)
        ^ colored_piece_bits(board, Color::White, Piece::Bishop).rotate_left(11);
    let black = colored_piece_bits(board, Color::Black, Piece::Knight).rotate_left(23)
        ^ colored_piece_bits(board, Color::Black, Piece::Bishop).rotate_left(37);
    mix_correction_key(white ^ black)
}

pub(in crate::search) fn non_pawn_correction_key(board: &Board, color: Color) -> u64 {
    let pieces = colored_piece_bits(board, color, Piece::Rook)
        ^ colored_piece_bits(board, color, Piece::Queen).rotate_left(13)
        ^ colored_piece_bits(board, color, Piece::King).rotate_left(29);
    mix_correction_key(pieces)
}

pub(in crate::search) fn colored_piece_bits(board: &Board, color: Color, piece: Piece) -> u64 {
    crate::chess::colored_pieces(board, color, piece).0
}

pub(in crate::search) fn mix_correction_key(mut key: u64) -> u64 {
    key ^= key >> 33;
    key = key.wrapping_mul(0xff51afd7ed558ccd);
    key ^= key >> 33;
    key = key.wrapping_mul(0xc4ceb9fe1a85ec53);
    key ^ (key >> 33)
}

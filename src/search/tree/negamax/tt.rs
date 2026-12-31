use crate::evaluation::DRAW_SCORE;

use crate::search::{
    constants::MAX_PV_LENGTH,
    root::outcome::{SearchOutcome, terminal_outcome},
    state::{
        context::SearchContext,
        position::Position,
        position_key::{is_repetition, position_key},
        stack::{PrincipalVariation, SearchStack},
        transposition::{Bound, TranspositionEntry, is_mate_score, rule50_safe_tt_score, score_from_tt},
    },
    tree::scoring::terminal_score,
};

pub(super) fn tt_cutoff(
    position: &Position,
    depth: u32,
    alpha: i32,
    beta: i32,
    tt_entry: Option<TranspositionEntry>,
    context: &SearchContext<'_>,
    stack: &mut SearchStack,
) -> Option<SearchOutcome> {
    let board = position.board();
    let entry = tt_entry?;
    if !rule50_safe_tt_score(entry.score, crate::chess::halfmove_clock(board))
        || u32::from(entry.depth) < depth
    {
        return None;
    }
    let entry_score = score_from_tt(entry.score, stack.ply);
    if beta > alpha.saturating_add(1) && is_mate_score(entry_score) {
        return None;
    }
    match entry.bound {
        Bound::Exact if beta > alpha.saturating_add(1) => {
            let cutoff = tt_cutoff_pv(position, entry.best_move, context, depth);
            let outcome = match cutoff.status {
                TtPvStatus::Complete => terminal_outcome(entry_score, false),
                TtPvStatus::RepetitionDraw => terminal_outcome(DRAW_SCORE, true),
                TtPvStatus::Incomplete | TtPvStatus::IllegalMove => return None,
            };
            stack.pv = cutoff.pv;
            Some(outcome)
        }
        Bound::Exact => Some(terminal_outcome(entry_score, false)),
        Bound::Lower if entry_score >= beta => Some(terminal_outcome(entry_score, false)),
        Bound::Upper if entry_score <= alpha => Some(terminal_outcome(entry_score, false)),
        _ => None,
    }
}

struct TtCutoffPv {
    pv: PrincipalVariation,
    status: TtPvStatus,
}

enum TtPvStatus {
    Complete,
    RepetitionDraw,
    Incomplete,
    IllegalMove,
}

fn tt_cutoff_pv(
    position: &Position,
    first_move: Option<crate::Move>,
    context: &SearchContext<'_>,
    depth: u32,
) -> TtCutoffPv {
    let mut board = position.board().clone();
    let mut next_move = first_move;
    let mut repetition_keys = position.repetition_keys().to_vec();
    let target_len = depth.min(MAX_PV_LENGTH as u32) as usize;
    let mut pv = PrincipalVariation::new();
    while pv.len() < target_len {
        let Some(mv) = next_move else {
            return finish_tt_cutoff_pv(pv, TtPvStatus::Incomplete);
        };
        if !crate::chess::is_legal(&board, mv) {
            return finish_tt_cutoff_pv(pv, TtPvStatus::IllegalMove);
        }
        pv.push(mv);
        crate::chess::play_unchecked(&mut board, mv);
        let key = position_key(&board);
        let repetition = is_repetition(key, crate::chess::halfmove_clock(&board), &repetition_keys);
        let movegen = crate::chess::MoveGenState::new(&board);
        if terminal_score(&board, &movegen, repetition, pv.len() as u16).is_some() {
            let status = if repetition {
                TtPvStatus::RepetitionDraw
            } else {
                TtPvStatus::Complete
            };
            return finish_tt_cutoff_pv(pv, status);
        }
        repetition_keys.push(key);
        if pv.len() == target_len {
            break;
        }
        let remaining_depth = depth.saturating_sub(pv.len() as u32);
        let Some(entry) = context.transposition_table().probe(key) else {
            return finish_tt_cutoff_pv(pv, TtPvStatus::Incomplete);
        };
        if entry.bound != Bound::Exact || u32::from(entry.depth) < remaining_depth {
            return finish_tt_cutoff_pv(pv, TtPvStatus::Incomplete);
        }
        next_move = entry.best_move;
    }
    finish_tt_cutoff_pv(pv, TtPvStatus::Complete)
}

fn finish_tt_cutoff_pv(mut pv: PrincipalVariation, status: TtPvStatus) -> TtCutoffPv {
    pv.reverse();
    TtCutoffPv { pv, status }
}

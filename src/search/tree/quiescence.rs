use crate::{
    Board, GameStatus, Move,
    chess::MoveGenState,
    evaluation::{DRAW_SCORE, LOSS_SCORE},
};

use super::{
    pruning::{apply_mate_distance_pruning, should_q_delta_prune_capture},
    scoring::immediate_terminal_score,
};
use crate::search::{
    constants::*,
    moves::{
        move_generation::{MoveFilter, collect_moves_into, priority_move_for_node},
        move_ordering::MovePicker,
        see::{move_checkers, static_exchange_eval_for_move},
    },
    root::outcome::{SearchOutcome, is_better_score, terminal_outcome},
    state::{
        context::SearchContext,
        position::Position,
        position_key::{PositionKey, position_key},
        stack::{SearchStack, update_pv},
        transposition::{Bound, TranspositionEntry, rule50_safe_tt_score, score_from_tt},
    },
};

pub(in crate::search) fn quiescence(
    position: &mut Position,
    mut alpha: i32,
    mut beta: i32,
    previous_pv: &[Move],
    context: &mut SearchContext<'_>,
    stack: &mut SearchStack,
) -> Option<SearchOutcome> {
    stack.pv.clear();
    let repetition = position.repetition();
    let move_context = stack.move_context;
    let ply = stack.ply;
    context.enter_node(ply);
    context.clear_static_eval_at_ply(ply);
    if context.should_stop() {
        return None;
    }
    let movegen = MoveGenState::new(position.board());
    if let Some(score) = immediate_terminal_score(position.board(), &movegen, repetition, ply) {
        return Some(terminal_outcome(score, repetition));
    }
    let in_check = movegen.in_check();
    if let Some(score) = apply_mate_distance_pruning(&mut alpha, &mut beta, ply) {
        return Some(terminal_outcome(score, false));
    }
    let key = position_key(position.board());
    let use_tt = !repetition;
    let tt_entry = if use_tt {
        context.transposition_table().probe(key)
    } else {
        None
    };
    if let Some(entry) = tt_entry
        && let Some(outcome) = qsearch_tt_cutoff(position.board(), entry, alpha, beta, stack)
    {
        return Some(outcome);
    }
    let alpha_start = alpha;
    if ply as usize >= MAX_ORDERING_PLY {
        let (score, raw_static_eval) = if in_check {
            (LOSS_SCORE.saturating_add(ply as i32), None)
        } else {
            let raw = position.eval();
            (
                context.corrected_static_eval(position.board(), raw, move_context),
                Some(raw),
            )
        };
        if raw_static_eval.is_some() {
            context.record_static_eval_at_ply(ply, score);
        }
        qsearch_store(
            context,
            use_tt,
            key,
            score,
            alpha_start,
            beta,
            None,
            raw_static_eval,
            ply,
        );
        return Some(terminal_outcome(score, false));
    }

    let raw_static_eval = tt_entry.and_then(|entry| entry.static_eval());
    let mut raw_stand_pat = None;
    let stand_pat = if in_check {
        None
    } else {
        let raw_eval = raw_static_eval.unwrap_or_else(|| position.eval());
        raw_stand_pat = Some(raw_eval);
        let stand_pat = context.corrected_static_eval(position.board(), raw_eval, move_context);
        context.record_static_eval_at_ply(ply, stand_pat);
        if stand_pat >= beta {
            qsearch_store(
                context,
                use_tt,
                key,
                stand_pat,
                alpha_start,
                beta,
                None,
                Some(raw_eval),
                ply,
            );
            return Some(terminal_outcome(stand_pat, false));
        }
        alpha = alpha.max(stand_pat);
        Some(stand_pat)
    };

    let futility = stand_pat.map(|eval| eval + QSEARCH_FUTILITY_MARGIN);
    let pv_move = previous_pv.last().copied();
    let tt_move = tt_entry.and_then(|entry| entry.best_move);
    let priority_move = priority_move_for_node(position.board(), pv_move, tt_move, in_check);
    let filter = if in_check {
        MoveFilter::All
    } else {
        MoveFilter::Tactical
    };
    let mut moves = MovePicker::new();
    collect_moves_into(
        position.board(),
        &movegen,
        filter,
        priority_move,
        move_context,
        ply,
        &mut moves,
    );
    let mut best = SearchOutcome {
        score: stand_pat.unwrap_or(i32::MIN),
        repetition_draw: false,
    };
    let mut found_move = false;
    let mut searched_moves = 0_u32;

    while let Some(ordered) = moves.next(position.board(), context.ordering()) {
        found_move = true;
        if in_check && searched_moves >= QSEARCH_MAX_EVASION_MOVES() && Some(ordered.mv) != pv_move
        {
            continue;
        }
        if let Some(bound) = futility
            && bound <= alpha
            && ordered.see.unwrap_or_else(|| {
                static_exchange_eval_for_move(
                    position.board(),
                    ordered.mv,
                    ordered.moving_piece,
                    ordered.captured_piece,
                )
            }) <= 0
        {
            if bound > best.score {
                best = terminal_outcome(bound, false);
                stack.pv.clear();
            }
            continue;
        }
        let checkers = if !in_check
            && Some(ordered.mv) != pv_move
            && let Some(stand_pat) = stand_pat
            && let Some(captured_piece) = ordered.captured_piece
            && should_q_delta_prune_capture(
                stand_pat,
                alpha,
                captured_piece,
                ordered.mv.promotion,
                ordered.moving_piece,
            )
        {
            let checkers = move_checkers(
                position.board(),
                ordered.mv,
                ordered.moving_piece,
                Some(captured_piece),
            );
            if checkers.is_empty() {
                continue;
            }
            Some(checkers)
        } else {
            None
        };

        let mut next = position.make_move_with_checkers(
            ordered.mv,
            ordered.moving_piece,
            ordered.captured_piece,
            checkers,
            |key| context.transposition_table().prefetch(key),
        );
        let child_move_context = move_context.after_move(ordered.mv, ordered.moving_piece);
        let mut child_stack = SearchStack::new(child_move_context, ply + 1);
        let child_pv = if Some(ordered.mv) == pv_move && !previous_pv.is_empty() {
            &previous_pv[..previous_pv.len() - 1]
        } else {
            &[]
        };
        let child = quiescence(
            &mut next,
            -beta,
            -alpha,
            child_pv,
            context,
            &mut child_stack,
        );
        drop(next);
        let child = child?;
        searched_moves += 1;
        let child_score = -child.score;
        let raised_alpha = is_better_score(child_score, child.repetition_draw, &best);
        if raised_alpha {
            best = -child;
            update_pv(&mut stack.pv, ordered.mv, &child_stack.pv);
        }
        alpha = alpha.max(child_score);
        let caused_cutoff = alpha >= beta;
        if caused_cutoff {
            break;
        }
    }

    if found_move {
        if !best.repetition_draw {
            qsearch_store(
                context,
                use_tt,
                key,
                best.score,
                alpha_start,
                beta,
                stack.pv.last().copied(),
                raw_static_eval.or(raw_stand_pat),
                ply,
            );
        }
        Some(best)
    } else if let Some(stand_pat) = stand_pat {
        if crate::chess::status_with_movegen(position.board(), &movegen) == GameStatus::Drawn {
            return Some(terminal_outcome(DRAW_SCORE, false));
        }
        qsearch_store(
            context,
            use_tt,
            key,
            stand_pat,
            alpha_start,
            beta,
            None,
            raw_static_eval.or(raw_stand_pat),
            ply,
        );
        Some(terminal_outcome(stand_pat, false))
    } else {
        let score = LOSS_SCORE.saturating_add(ply as i32);
        qsearch_store(
            context,
            use_tt,
            key,
            score,
            alpha_start,
            beta,
            None,
            None,
            ply,
        );
        Some(terminal_outcome(score, false))
    }
}

fn qsearch_tt_cutoff(
    board: &Board,
    entry: TranspositionEntry,
    alpha: i32,
    beta: i32,
    stack: &mut SearchStack,
) -> Option<SearchOutcome> {
    if !rule50_safe_tt_score(entry.score, crate::chess::halfmove_clock(board)) {
        return None;
    }
    let score = score_from_tt(entry.score, stack.ply);
    match entry.bound {
        Bound::Exact => {
            if let Some(mv) = entry
                .best_move
                .filter(|&mv| crate::chess::is_legal(board, mv))
            {
                stack.pv.push(mv);
            }
            Some(terminal_outcome(score, false))
        }
        Bound::Lower if score >= beta => Some(terminal_outcome(score, false)),
        Bound::Upper if score <= alpha => Some(terminal_outcome(score, false)),
        _ => None,
    }
}

fn qsearch_store(
    context: &mut SearchContext<'_>,
    use_tt: bool,
    key: PositionKey,
    score: i32,
    alpha_start: i32,
    beta: i32,
    best_move: Option<Move>,
    static_eval: Option<i32>,
    ply: u16,
) {
    if !use_tt {
        return;
    }
    let bound = if score <= alpha_start {
        Bound::Upper
    } else if score >= beta {
        Bound::Lower
    } else {
        Bound::Exact
    };
    context
        .transposition_table()
        .store(key, 0, score, bound, best_move, static_eval, ply);
}

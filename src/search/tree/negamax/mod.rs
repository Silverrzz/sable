mod tt;

use crate::{Board, Move, chess::MoveGenState};

use super::{
    pruning::{
        apply_mate_distance_pruning, can_try_see_pruning, can_use_static_eval,
        can_use_static_eval_pruning, internal_iterative_reduction, is_see_prune_candidate,
        is_sparse_pawnless_endgame, is_zugzwang_prone, late_move_reduction, null_move_reduction,
        requires_full_mate_search, should_futility_prune_quiet, should_prune_late_quiet,
        should_reverse_futility_prune, should_try_null_move, should_try_razoring,
        should_verify_null_move,
    },
    quiescence::quiescence,
    scoring::immediate_terminal_score,
};
use crate::search::{
    constants::*,
    moves::{
        move_generation::{MoveFilter, collect_moves_into, priority_move_for_node},
        move_ordering::{MovePicker, ScoredMove},
        see::{move_checkers, static_exchange_eval_for_move, static_exchange_eval_for_quiet_move},
    },
    root::outcome::{SearchOutcome, is_better_score, terminal_outcome},
    state::{
        context::SearchContext,
        correction_history::should_update_correction_history,
        move_context::MoveContext,
        position::Position,
        position_key::position_key,
        stack::{SearchStack, update_pv},
        transposition::{Bound, is_mate_score, rule50_safe_tt_score, score_from_tt},
    },
};

use tt::tt_cutoff;

#[derive(Clone, Copy)]
pub(super) struct StaticEvalState {
    pub(super) raw: Option<i32>,
    pub(super) corrected: Option<i32>,
    pub(super) can_prune: bool,
    pub(super) improving: bool,
}

pub(in crate::search) fn negamax(
    position: &mut Position,
    depth: u32,
    mut alpha: i32,
    mut beta: i32,
    previous_pv: &[Move],
    context: &mut SearchContext<'_>,
    stack: &mut SearchStack,
) -> Option<SearchOutcome> {
    let repetition = position.repetition();
    if depth == 0 {
        return quiescence(position, alpha, beta, previous_pv, context, stack);
    }

    stack.pv.clear();
    let move_context = stack.move_context;
    let ply = stack.ply;
    let excluded_move = stack.excluded_move;
    context.enter_node(ply);
    context.clear_static_eval_at_ply(ply);
    if context.should_stop() {
        return None;
    }
    let movegen = MoveGenState::new(position.board());
    if let Some(score) = immediate_terminal_score(position.board(), &movegen, repetition, ply) {
        return Some(terminal_outcome(score, repetition));
    }
    let alpha_start = alpha;
    let is_pv_node = beta > alpha.saturating_add(1);
    let key = position_key(position.board());
    let use_tt = !repetition && excluded_move.is_none();
    let tt_entry = if use_tt {
        context.transposition_table().probe(key)
    } else {
        None
    };
    if let Some(outcome) = tt_cutoff(position, depth, alpha, beta, tt_entry, context, stack) {
        return Some(outcome);
    }

    let in_check = movegen.in_check();
    let needs_full_mate_search = requires_full_mate_search(alpha, beta);
    let expected_cut_node = !is_pv_node && beta == alpha.saturating_add(1);
    let has_reliable_hash_move = tt_entry.is_some_and(|entry| {
        entry.best_move.is_some() && u32::from(entry.depth).saturating_add(2) >= depth
    });
    let iir = if excluded_move.is_none() {
        internal_iterative_reduction(
            depth,
            repetition,
            is_pv_node,
            expected_cut_node,
            in_check,
            needs_full_mate_search,
            has_reliable_hash_move,
        )
    } else {
        0
    };
    let depth = depth.saturating_sub(iir);
    if let Some(score) = apply_mate_distance_pruning(&mut alpha, &mut beta, ply) {
        return Some(terminal_outcome(score, false));
    }
    let can_eval = can_use_static_eval(repetition, in_check, alpha, beta);
    let raw_static_eval = can_eval.then(|| {
        tt_entry
            .and_then(|entry| entry.static_eval())
            .unwrap_or_else(|| position.eval())
    });
    let corrected_static_eval = raw_static_eval
        .map(|raw| context.corrected_static_eval(position.board(), raw, move_context));
    let improving =
        corrected_static_eval.is_some_and(|eval| context.is_static_eval_improving(ply, eval));
    if let Some(eval) = corrected_static_eval {
        context.record_static_eval_at_ply(ply, eval);
    }
    let static_eval = StaticEvalState {
        raw: raw_static_eval,
        corrected: corrected_static_eval,
        can_prune: can_use_static_eval_pruning(repetition, is_pv_node, in_check, alpha, beta),
        improving,
    };

    let pruning_eval = if static_eval.can_prune
        && let (Some(eval), Some(entry)) = (static_eval.corrected, tt_entry)
        && !is_mate_score(entry.score)
        && rule50_safe_tt_score(entry.score, crate::chess::halfmove_clock(position.board()))
    {
        Some(match entry.bound {
            Bound::Exact => entry.score,
            Bound::Lower => eval.max(entry.score),
            Bound::Upper => eval.min(entry.score),
        })
    } else {
        static_eval.corrected
    };

    if static_eval.can_prune
        && let Some(eval) = pruning_eval
    {
        if let Some(score) = should_reverse_futility_prune(depth, eval, beta, static_eval.improving)
        {
            return Some(terminal_outcome(score, false));
        }
        if should_try_razoring(depth, eval, alpha) {
            let mut razor_stack = SearchStack::new(move_context, ply);
            let razor = quiescence(position, alpha, beta, &[], context, &mut razor_stack)?;
            if razor.score <= alpha {
                stack.pv = razor_stack.pv;
                return Some(razor);
            }
        }
    }

    if !needs_full_mate_search
        && should_try_null_move(
            position.board(),
            depth,
            is_pv_node,
            in_check,
            stack.allow_null_move,
        )
        && let Some(null_eval) = pruning_eval.filter(|eval| *eval >= beta)
    {
        let sparse_endgame = is_sparse_pawnless_endgame(position.board());
        let zugzwang_prone = is_zugzwang_prone(position.board());
        let reduction = null_move_reduction(depth, null_eval, beta, sparse_endgame, zugzwang_prone);
        let null_depth = depth.saturating_sub(1 + reduction);
        let null_alpha = beta.saturating_neg();
        let null_beta = null_alpha.saturating_add(1);
        let mut next = position.make_null_move();
        let mut null_stack = SearchStack::new(move_context.without_moves(), ply + 1);
        null_stack.allow_null_move = false;
        let null_result = negamax(
            &mut next,
            null_depth,
            null_alpha,
            null_beta,
            &[],
            context,
            &mut null_stack,
        );
        drop(next);
        let null_result = null_result?;
        if -null_result.score >= beta {
            let verified = if should_verify_null_move(depth, sparse_endgame, zugzwang_prone) {
                let mut verification_stack = SearchStack::new(move_context, ply);
                verification_stack.allow_null_move = false;
                negamax(
                    position,
                    depth.saturating_sub(reduction),
                    beta.saturating_sub(1),
                    beta,
                    &[],
                    context,
                    &mut verification_stack,
                )?
                .score
                    >= beta
            } else {
                true
            };
            if verified {
                return Some(terminal_outcome(beta, false));
            }
        }
    }

    if depth >= PROBCUT_MIN_DEPTH()
        && !is_pv_node
        && !in_check
        && !needs_full_mate_search
        && !repetition
        && excluded_move.is_none()
        && static_eval.corrected.is_some()
    {
        let probcut_beta = beta.saturating_add(PROBCUT_MARGIN());
        let child_alpha = probcut_beta.saturating_neg();
        let child_beta = child_alpha.saturating_add(1);
        let probcut_depth = depth.saturating_sub(PROBCUT_DEPTH_REDUCTION()).max(1);
        let tt_move = tt_entry.and_then(|entry| entry.best_move);
        let mut moves = MovePicker::new();
        collect_moves_into(
            position.board(),
            &movegen,
            MoveFilter::Tactical,
            tt_move,
            move_context,
            ply,
            &mut moves,
        );

        while let Some(ordered) = moves.next(position.board(), context.ordering()) {
            let see = ordered.see.unwrap_or_else(|| {
                static_exchange_eval_for_move(
                    position.board(),
                    ordered.mv,
                    ordered.moving_piece,
                    ordered.captured_piece,
                )
            });
            if see < PROBCUT_SEE_THRESHOLD() {
                continue;
            }

            let mut next = position.make_move_with_checkers(
                ordered.mv,
                ordered.moving_piece,
                ordered.captured_piece,
                None,
                |key| context.transposition_table().prefetch(key),
            );
            let child_move_context = move_context.after_move(ordered.mv, ordered.moving_piece);
            let mut child_stack = SearchStack::new(child_move_context, ply + 1);

            let qsearch = quiescence(
                &mut next,
                child_alpha,
                child_beta,
                &[],
                context,
                &mut child_stack,
            );
            let Some(qsearch) = qsearch else {
                drop(next);
                return None;
            };
            if -qsearch.score < probcut_beta {
                drop(next);
                continue;
            }

            let reduced = negamax(
                &mut next,
                probcut_depth,
                child_alpha,
                child_beta,
                &[],
                context,
                &mut child_stack,
            );
            drop(next);
            let reduced = reduced?;

            let score = -reduced.score;
            if score >= probcut_beta {
                context.transposition_table().store(
                    key,
                    probcut_depth,
                    score,
                    Bound::Lower,
                    Some(ordered.mv),
                    static_eval.raw,
                    ply,
                );
                return Some(terminal_outcome(score, false));
            }
        }
    }

    let pv_move = previous_pv.last().copied();
    let tt_move = tt_entry.and_then(|entry| entry.best_move);
    let priority_move = priority_move_for_node(position.board(), pv_move, tt_move, in_check);
    let mut moves = MovePicker::new();
    collect_moves_into(
        position.board(),
        &movegen,
        MoveFilter::All,
        priority_move,
        move_context,
        ply,
        &mut moves,
    );
    let mut best = SearchOutcome {
        score: i32::MIN,
        repetition_draw: false,
    };
    let mut searched_moves = 0_u32;
    let mut captures_tried = 0_u32;
    let mut found_move = false;
    let child_depth = depth - 1;
    while let Some(ordered) = moves.next(position.board(), context.ordering()) {
        if Some(ordered.mv) == excluded_move {
            continue;
        }
        found_move = true;
        let capture_prune = see_capture_prune(
            position.board(),
            ordered,
            depth,
            is_pv_node,
            in_check,
            needs_full_mate_search,
            pv_move,
            captures_tried,
        );
        if capture_prune.pruned {
            captures_tried += 1;
            continue;
        }
        let checkers = capture_prune.checkers.or_else(|| {
            ordered.is_quiet.then(|| {
                move_checkers(
                    position.board(),
                    ordered.mv,
                    ordered.moving_piece,
                    ordered.captured_piece,
                )
            })
        });
        let gives_check = checkers.is_some_and(|checkers| !checkers.is_empty());
        if should_static_prune_quiet(
            static_eval,
            depth,
            alpha,
            ordered,
            searched_moves,
            gives_check,
        ) {
            continue;
        }
        if ordered.is_quiet
            && !in_check
            && best.score > crate::evaluation::LOSS_SCORE + MATE_PRUNING_GUARD
            && context.ordering().quiet_pruning_score(
                position.board(),
                ordered.mv,
                ordered.moving_piece,
                move_context,
            ) < QUIET_HISTORY_PRUNING_BASE()
                + QUIET_HISTORY_PRUNING_SCALE() * (depth * depth) as i32
        {
            moves.skip_quiets();
            continue;
        }
        if see_quiet_prune(
            position.board(),
            ordered,
            depth,
            is_pv_node,
            in_check,
            needs_full_mate_search,
            pv_move,
            searched_moves,
            gives_check,
        ) {
            continue;
        }

        let extension = if excluded_move.is_some()
            || in_check
            || needs_full_mate_search
            || depth < SINGULAR_EXTENSION_MIN_DEPTH()
            || Some(ordered.mv) != tt_move
        {
            0
        } else if let Some(entry) = tt_entry
            && matches!(entry.bound, Bound::Lower | Bound::Exact)
            && u32::from(entry.depth).saturating_add(SINGULAR_EXTENSION_TT_DEPTH_MARGIN()) >= depth
            && !is_mate_score(score_from_tt(entry.score, ply))
        {
            let tt_score = score_from_tt(entry.score, ply);
            let singular_beta = tt_score.saturating_sub(SINGULAR_EXTENSION_BASE_MARGIN());
            let mut excluded_stack = SearchStack::new(move_context, ply);
            excluded_stack.allow_null_move = false;
            excluded_stack.excluded_move = Some(ordered.mv);
            let excluded = negamax(
                position,
                depth.saturating_sub(1) / 2,
                singular_beta.saturating_sub(1),
                singular_beta,
                &[],
                context,
                &mut excluded_stack,
            )?;
            if excluded.score < singular_beta {
                let double_beta = tt_score.saturating_sub(DOUBLE_SINGULAR_EXTENSION_BASE_MARGIN());
                let triple_beta = tt_score.saturating_sub(TRIPLE_SINGULAR_EXTENSION_BASE_MARGIN());
                if !is_pv_node && excluded.score < triple_beta {
                    3
                } else if !is_pv_node && excluded.score < double_beta {
                    2
                } else {
                    1
                }
            } else if !is_pv_node && singular_beta >= beta {
                return Some(terminal_outcome(singular_beta, false));
            } else if tt_score >= beta {
                -2
            } else {
                0
            }
        } else {
            0
        };

        let reduction = if needs_full_mate_search {
            0
        } else {
            late_move_reduction(
                depth,
                searched_moves,
                is_pv_node,
                ordered.is_quiet,
                in_check,
                gives_check,
                static_eval.improving,
                || {
                    context.ordering().reduction_adjustment(
                        position.board(),
                        ordered.mv,
                        move_context,
                        ply,
                    )
                },
            )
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
        let full_depth = child_depth.saturating_add_signed(extension);
        let scout_beta = alpha.saturating_neg();
        let scout_alpha = scout_beta.saturating_sub(1);
        let scout =
            reduction > 0 || (is_pv_node && searched_moves > 0 && beta > alpha.saturating_add(1));
        let (search_alpha, search_beta) = if scout {
            (scout_alpha, scout_beta)
        } else {
            (beta.saturating_neg(), alpha.saturating_neg())
        };
        let mut child = negamax(
            &mut next,
            full_depth.saturating_sub(reduction),
            search_alpha,
            search_beta,
            if scout { &[] } else { child_pv },
            context,
            &mut child_stack,
        );
        if scout
            && child
                .as_ref()
                .is_some_and(|child| -child.score > alpha && (reduction > 0 || -child.score < beta))
        {
            child = negamax(
                &mut next,
                full_depth,
                beta.saturating_neg(),
                alpha.saturating_neg(),
                child_pv,
                context,
                &mut child_stack,
            );
        }
        drop(next);
        let child = child?;
        if ordered.captured_piece.is_some() {
            captures_tried += 1;
        }
        searched_moves += 1;
        let child_score = -child.score;
        if child_score <= alpha {
            moves.record_searched(ordered.ordinal);
        }
        if is_better_score(child_score, child.repetition_draw, &best) {
            best = -child;
            update_pv(&mut stack.pv, ordered.mv, &child_stack.pv);
        }
        alpha = alpha.max(best.score);
        if alpha >= beta {
            record_cutoff_and_failures(
                position.board(),
                &moves,
                ordered,
                move_context,
                depth,
                ply,
                context,
            );
            break;
        }
    }

    if !found_move && excluded_move.is_none() {
        let score = if in_check {
            crate::evaluation::LOSS_SCORE.saturating_add(ply as i32)
        } else {
            crate::evaluation::DRAW_SCORE
        };
        return Some(terminal_outcome(score, false));
    }

    if excluded_move.is_some() && best.score == i32::MIN {
        best = terminal_outcome(alpha, false);
    }

    let bound = if best.score <= alpha_start {
        Bound::Upper
    } else if best.score >= beta {
        Bound::Lower
    } else {
        Bound::Exact
    };
    let best_move = stack.pv.last().copied();
    if use_tt
        && !best.repetition_draw
        && let Some(raw_eval) = static_eval.raw
        && let Some(corrected_eval) = static_eval.corrected
        && should_update_correction_history(
            position.board(),
            best_move,
            bound,
            corrected_eval,
            best.score,
        )
    {
        context.update_correction_history(
            position.board(),
            move_context,
            raw_eval,
            best.score,
            depth,
        );
    }
    if use_tt && !best.repetition_draw {
        context.transposition_table().store(
            key,
            depth,
            best.score,
            bound,
            best_move,
            static_eval.raw,
            ply,
        );
    }
    Some(best)
}

struct SeeCapturePruneResult {
    checkers: Option<crate::chess::BitBoard>,
    pruned: bool,
}

fn see_capture_prune(
    board: &Board,
    ordered: ScoredMove,
    depth: u32,
    is_pv_node: bool,
    in_check: bool,
    needs_full_mate_search: bool,
    pv_move: Option<Move>,
    captures_tried: u32,
) -> SeeCapturePruneResult {
    if in_check || needs_full_mate_search || Some(ordered.mv) == pv_move {
        return SeeCapturePruneResult {
            checkers: None,
            pruned: false,
        };
    }
    let Some(captured_piece) = ordered.captured_piece else {
        return SeeCapturePruneResult {
            checkers: None,
            pruned: false,
        };
    };
    if !can_try_see_pruning(depth, is_pv_node, captures_tried) {
        return SeeCapturePruneResult {
            checkers: None,
            pruned: false,
        };
    }
    let see = ordered.see.unwrap_or_else(|| {
        static_exchange_eval_for_move(
            board,
            ordered.mv,
            ordered.moving_piece,
            ordered.captured_piece,
        )
    });
    if !is_see_prune_candidate(depth, is_pv_node, captures_tried, see) {
        return SeeCapturePruneResult {
            checkers: None,
            pruned: false,
        };
    }
    let checkers = move_checkers(
        board,
        ordered.mv,
        ordered.moving_piece,
        Some(captured_piece),
    );
    SeeCapturePruneResult {
        checkers: Some(checkers),
        pruned: checkers.is_empty(),
    }
}

fn see_quiet_prune(
    board: &Board,
    ordered: ScoredMove,
    depth: u32,
    is_pv_node: bool,
    in_check: bool,
    needs_full_mate_search: bool,
    pv_move: Option<Move>,
    searched_moves: u32,
    gives_check: bool,
) -> bool {
    if in_check
        || needs_full_mate_search
        || !ordered.is_quiet
        || gives_check
        || Some(ordered.mv) == pv_move
        || !can_try_see_pruning(depth, is_pv_node, searched_moves)
    {
        return false;
    }
    let see = static_exchange_eval_for_quiet_move(board, ordered.mv, ordered.moving_piece);
    is_see_prune_candidate(depth, is_pv_node, searched_moves, see)
}

fn should_static_prune_quiet(
    static_eval: StaticEvalState,
    depth: u32,
    alpha: i32,
    ordered: ScoredMove,
    searched_moves: u32,
    gives_check: bool,
) -> bool {
    if !static_eval.can_prune || !ordered.is_quiet || searched_moves == 0 || gives_check {
        return false;
    }
    let Some(eval) = static_eval.corrected else {
        return false;
    };
    should_futility_prune_quiet(depth, eval, alpha, static_eval.improving)
        || should_prune_late_quiet(depth, searched_moves, ordered.score, static_eval.improving)
}

fn record_cutoff_and_failures(
    board: &Board,
    moves: &MovePicker,
    ordered: ScoredMove,
    move_context: MoveContext,
    depth: u32,
    ply: u16,
    context: &mut SearchContext<'_>,
) {
    let side = crate::chess::side_to_move(board);
    if ordered.is_quiet {
        context.ordering_mut().record_quiet_cutoff(
            board,
            side,
            ordered.mv,
            move_context,
            depth,
            ply,
        );
    } else if let Some(captured_piece) = ordered.captured_piece {
        context.ordering_mut().record_capture_cutoff(
            side,
            ordered.moving_piece,
            ordered.mv,
            Some(captured_piece),
            depth,
        );
    }

    for candidate in moves.searched_candidates() {
        if candidate.mv == ordered.mv {
            break;
        }
        if candidate.is_quiet() && !ordered.is_quiet {
            continue;
        }
        if candidate.is_quiet() {
            context.ordering_mut().record_quiet_failure(
                board,
                side,
                move_context,
                candidate.mv,
                candidate.moving_piece,
                depth,
            );
        } else if let Some(captured_piece) = candidate.captured_piece {
            context.ordering_mut().record_capture_failure(
                side,
                candidate.mv,
                candidate.moving_piece,
                captured_piece,
                depth,
            );
        }
    }
}

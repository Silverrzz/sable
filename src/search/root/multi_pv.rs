use crate::Move;

use super::super::{
    moves::move_generation::ordered_root_moves,
    state::{
        context::SearchContext,
        move_context::MoveContext,
        position::Position,
        stack::{PrincipalVariation, update_pv},
    },
};
use super::{
    depth::search_root_child,
    outcome::{SearchOutcome, debug_validate_pv, is_better_root_score},
};

#[derive(Clone, Debug)]
pub(in crate::search) struct RootMoveResult {
    pub(in crate::search) mv: Move,
    pub(in crate::search) score: i32,
    pub(in crate::search) repetition_draw: bool,
    pub(in crate::search) pv: Vec<Move>,
}

pub(in crate::search) fn search_root_multi_pv_iteration(
    position: &mut Position,
    candidate_moves: &[Move],
    depth: u32,
    previous_results: &[RootMoveResult],
    requested_multi_pv: usize,
    context: &mut SearchContext<'_>,
) -> Option<Vec<RootMoveResult>> {
    context.refresh_static_eval_at_ply(position, MoveContext::default(), 0);
    let root_repetitions = position.root_repetition_count();
    let previous_best = previous_results.first().map(|result| result.mv);
    let moves = ordered_root_moves(position.board(), candidate_moves, previous_best, context.ordering());
    let mut results = Vec::with_capacity(moves.len());

    for (move_index, ordered) in moves.into_iter().enumerate() {
        if context.should_stop() {
            return None;
        }
        let previous_pv = previous_results
            .iter()
            .find(|result| result.mv == ordered.mv)
            .map(|result| result.pv.as_slice())
            .unwrap_or(&[]);
        let mv = ordered.mv;
        let (child, child_pv) = search_root_child(
            position,
            ordered,
            depth,
            previous_pv,
            Some(ordered.mv),
            i32::MIN + 1,
            i32::MAX,
            move_index as u32,
            false,
            context,
        )?;
        let outcome = -child;
        let mut pv = PrincipalVariation::new();
        update_pv(&mut pv, mv, &child_pv);
        debug_validate_pv(position.board(), &pv, "MULTIPV");
        results.push(RootMoveResult {
            mv,
            score: outcome.score,
            repetition_draw: outcome.repetition_draw,
            pv: pv.to_vec(),
        });
    }

    results.sort_by(|a, b| {
        let a_outcome = SearchOutcome {
            score: a.score,
            repetition_draw: a.repetition_draw,
        };
        let b_outcome = SearchOutcome {
            score: b.score,
            repetition_draw: b.repetition_draw,
        };
        if is_better_root_score(a.score, a.repetition_draw, &b_outcome, root_repetitions) {
            std::cmp::Ordering::Less
        } else if is_better_root_score(b.score, b.repetition_draw, &a_outcome, root_repetitions) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    results.truncate(requested_multi_pv.max(1));
    Some(results)
}

use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use crate::Board;

use super::{
    correction_history::CorrectionHistory, move_context::MoveContext, position::Position,
    transposition::TranspositionTable,
};
use crate::search::{constants::*, moves::move_ordering::MoveOrdering};

mod parts;

use parts::{NodeCounters, SearchClock, SearchControls, SearchHeuristics};

pub(in crate::search) struct SearchContext<'a> {
    clock: SearchClock,
    counters: NodeCounters<'a>,
    controls: SearchControls<'a>,
    heuristics: SearchHeuristics,
}

pub(in crate::search) struct SearchContextConfig<'a> {
    pub(in crate::search) started: Instant,
    pub(in crate::search) hard_time_ms: Option<u64>,
    pub(in crate::search) node_limit: Option<u64>,
    pub(in crate::search) soft_node_limit: Option<u64>,
    pub(in crate::search) stop_flag: Option<&'a AtomicBool>,
    pub(in crate::search) ponder_flag: Option<&'a AtomicBool>,
    pub(in crate::search) transposition_table: TranspositionTable,
    pub(in crate::search) search_state: PersistentSearchState,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PersistentSearchState {
    pub(in crate::search) ordering: MoveOrdering,
    pub(in crate::search) correction_history: CorrectionHistory,
}

impl PersistentSearchState {
    pub(in crate::search) fn decay(&mut self) {
        self.ordering.decay_persistent();
        self.correction_history.decay();
    }
}

impl<'a> SearchContext<'a> {
    pub(in crate::search) fn new(mut config: SearchContextConfig<'a>) -> Self {
        config.search_state.decay();
        let SearchContextConfig {
            started,
            hard_time_ms,
            node_limit,
            soft_node_limit,
            stop_flag,
            ponder_flag,
            transposition_table,
            search_state,
        } = config;

        let was_pondering = ponder_flag
            .map(|flag| flag.load(Ordering::Relaxed))
            .unwrap_or(false);
        let PersistentSearchState {
            mut ordering,
            correction_history,
        } = search_state;
        ordering.clear_search_local();
        Self {
            clock: SearchClock {
                timed_started: started,
            },
            counters: NodeCounters {
                nodes: 0,
                seldepth: 0,
                next_stop_check_node: 0,
                shared_nodes: None,
                published_nodes: 0,
            },
            controls: SearchControls {
                hard_time_ms,
                node_limit,
                soft_node_limit,
                stop_flag,
                lazy_stop_flag: None,
                ponder_flag,
                was_pondering,
            },
            heuristics: SearchHeuristics {
                static_eval_stack: [None; MAX_ORDERING_PLY],
                ordering,
                correction_history,
                transposition_table,
            },
        }
    }

    pub(in crate::search) fn refresh_static_eval_at_ply(
        &mut self,
        position: &mut Position,
        move_context: MoveContext,
        ply: u16,
    ) -> i32 {
        let raw_eval = position.eval();
        let static_eval = self.corrected_static_eval(position.board(), raw_eval, move_context);
        self.record_static_eval_at_ply(ply, static_eval);
        static_eval
    }

    pub(in crate::search) fn clear_static_eval_at_ply(&mut self, ply: u16) {
        if let Some(slot) = self.heuristics.static_eval_stack.get_mut(ply as usize) {
            *slot = None;
        }
    }

    pub(in crate::search) fn record_static_eval_at_ply(&mut self, ply: u16, static_eval: i32) {
        if let Some(slot) = self.heuristics.static_eval_stack.get_mut(ply as usize) {
            *slot = Some(static_eval);
        }
    }

    pub(in crate::search) fn is_static_eval_improving(&self, ply: u16, static_eval: i32) -> bool {
        for distance in [2_u16, 4] {
            let Some(parent_ply) = ply.checked_sub(distance) else {
                continue;
            };
            if let Some(previous_eval) = self
                .heuristics
                .static_eval_stack
                .get(parent_ply as usize)
                .and_then(|eval| *eval)
            {
                return static_eval > previous_eval;
            }
        }
        true
    }

    pub(in crate::search) fn corrected_static_eval(
        &self,
        board: &Board,
        raw_eval: i32,
        move_context: MoveContext,
    ) -> i32 {
        self.heuristics
            .correction_history
            .corrected_eval(board, raw_eval, move_context)
    }

    pub(in crate::search) fn update_continuation_correction(
        &mut self,
        board: &Board,
        context: MoveContext,
        depth: u32,
        diff: i64,
    ) {
        self.heuristics.correction_history.update_continuation(
            crate::chess::side_to_move(board),
            context,
            depth,
            diff,
        );
    }

    pub(in crate::search) fn update_correction_history(
        &mut self,
        board: &Board,
        raw_eval: i32,
        score: i32,
        depth: u32,
    ) {
        self.heuristics
            .correction_history
            .update(board, raw_eval, score, depth);
    }

    /// moves persistent tables out without cloning
    /// only call this when search is done with the context
    pub(in crate::search) fn take_persistent_state(&mut self) -> PersistentSearchState {
        PersistentSearchState {
            ordering: std::mem::take(&mut self.heuristics.ordering),
            correction_history: std::mem::take(&mut self.heuristics.correction_history),
        }
    }
}

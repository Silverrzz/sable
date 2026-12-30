use crate::{
    Board, Color, Move, Piece, Square,
    chess::{BitBoard, BoardParts},
};
use arrayvec::ArrayVec;

use super::{
    move_generation::{MoveFilter, tactical_move_score_with_history},
    see::{move_checkers, static_exchange_eval_for_move},
};
use crate::search::constants::*;
use crate::search::state::move_context::{ContextMove, MoveContext};

const CONTINUATION_HISTORY_PLY_COUNT: usize = 3;
const QUIET_HISTORY_LIMIT: i32 = 16384;
const QUIET_PRUNING_WEIGHTS: [i32; 4] = [1025, 980, 1080, 0];
const QUIET_ORDERING_WEIGHTS: [i32; 4] = [986, 1012, 1055, 768];
const CONTINUATION_BONUS: [(i32, i32, i32); 2] = [(131, 129, 2013), (127, 120, 2031)];
const CONTINUATION_MALUS: [(i32, i32, i32); 2] = [(139, 126, 2024), (127, 123, 2123)];
const CONTINUATION_HISTORY_SIZE: usize = 2 * CONTINUATION_HISTORY_PLY_COUNT * 6 * 64 * 6 * 64;

#[derive(Clone, Debug)]
pub(in crate::search) struct MoveOrdering {
    killers: [[Option<Move>; KILLER_SLOTS]; MAX_ORDERING_PLY],
    history: Vec<i32>,
    continuation_history: Vec<i32>,
    capture_history: Vec<i32>,
    counter_moves: Vec<Option<Move>>,
}

#[inline]
pub(in crate::search) fn ordering_ply(ply: u16) -> usize {
    (ply as usize).min(MAX_ORDERING_PLY - 1)
}

impl Default for MoveOrdering {
    fn default() -> Self {
        Self {
            killers: [[None; KILLER_SLOTS]; MAX_ORDERING_PLY],
            history: vec![0; 2 * 2 * 2 * 64 * 64],
            continuation_history: vec![0; CONTINUATION_HISTORY_SIZE],
            capture_history: vec![0; 2 * 6 * 64 * 6],
            counter_moves: vec![None; 2 * 64 * 64],
        }
    }
}

impl MoveOrdering {
    pub(in crate::search) fn clear_search_local(&mut self) {
        self.killers = [[None; KILLER_SLOTS]; MAX_ORDERING_PLY];
    }

    pub(in crate::search) fn decay_persistent(&mut self) {
        decay_history_table(&mut self.capture_history);
    }

    pub(in crate::search) fn history_index(
        side: usize,
        from_threatened: usize,
        to_threatened: usize,
        from: usize,
        to: usize,
    ) -> usize {
        (((((side * 2) + from_threatened) * 2 + to_threatened) * 64) + from) * 64 + to
    }

    fn quiet_history_index(board: &Board, side: Color, mv: Move) -> usize {
        let parts = BoardParts::from_board(board);
        let enemy = !side;
        Self::history_index(
            side as usize,
            parts.is_square_attacked(mv.from, enemy) as usize,
            parts.is_square_attacked(mv.to, enemy) as usize,
            mv.from as usize,
            mv.to as usize,
        )
    }

    pub(in crate::search) fn continuation_index(
        distance_index: usize,
        previous_piece: usize,
        previous_to: usize,
        moving_piece: usize,
        move_to: usize,
    ) -> usize {
        (((((distance_index * 6) + previous_piece) * 64 + previous_to) * 6 + moving_piece) * 64)
            + move_to
    }

    #[inline]
    fn continuation_base(distance_index: usize, previous: ContextMove) -> usize {
        Self::continuation_index(
            distance_index,
            previous.piece as usize,
            previous.mv.to as usize,
            0,
            0,
        )
    }

    pub(in crate::search) fn capture_index(
        side: usize,
        moving_piece: usize,
        to: usize,
        captured_piece: usize,
    ) -> usize {
        (((side * 6) + moving_piece) * 64 + to) * 6 + captured_piece
    }

    pub(in crate::search) fn counter_move_index(side: usize, from: usize, to: usize) -> usize {
        ((side * 64) + from) * 64 + to
    }

    pub(in crate::search) fn quiet_score(
        &self,
        board: &Board,
        _side: Color,
        mv: Move,
        move_context: MoveContext,
        _ply: u16,
    ) -> i32 {
        let moving_piece =
            crate::chess::piece_on(board, mv.from).expect("generated move must have a piece");
        self.quiet_history_score(
            board,
            mv,
            moving_piece,
            move_context,
            QUIET_ORDERING_WEIGHTS,
        )
    }

    pub(in crate::search) fn quiet_pruning_score(
        &self,
        board: &Board,
        mv: Move,
        moving_piece: Piece,
        context: MoveContext,
    ) -> i32 {
        self.quiet_history_score(board, mv, moving_piece, context, QUIET_PRUNING_WEIGHTS)
    }

    fn quiet_history_score(
        &self,
        board: &Board,
        mv: Move,
        moving_piece: Piece,
        context: MoveContext,
        weights: [i32; 4],
    ) -> i32 {
        let side = crate::chess::side_to_move(board);
        let continuation = [weights[1], weights[2], weights[3]];
        (self.history[Self::quiet_history_index(board, side, mv)] * weights[0]
            + self.continuation_score(side, context, moving_piece, mv, continuation))
            / 1024
    }

    fn continuation_score(
        &self,
        side: Color,
        context: MoveContext,
        moving_piece: Piece,
        mv: Move,
        weights: [i32; 3],
    ) -> i32 {
        let offset = moving_piece as usize * 64 + mv.to as usize;
        let base = side as usize * CONTINUATION_HISTORY_PLY_COUNT;
        context.continuations()
            .into_iter()
            .enumerate()
            .filter(|&(distance, _)| weights[distance] != 0)
            .filter_map(|(distance, previous)| {
                previous.map(|previous| {
                    self.continuation_history
                        [Self::continuation_base(base + distance, previous) + offset]
                        * weights[distance]
                })
            })
            .sum()
    }

    fn update_continuation_history(
        &mut self,
        side: Color,
        context: MoveContext,
        moving_piece: Piece,
        mv: Move,
        depth: u32,
        bonus: bool,
    ) {
        let offset = moving_piece as usize * 64 + mv.to as usize;
        let base_index = side as usize * CONTINUATION_HISTORY_PLY_COUNT;
        let indices = context.continuations();
        let total: i32 = indices[..2]
            .iter()
            .enumerate()
            .filter_map(|(distance, previous)| {
                previous.map(|previous| {
                    self.continuation_history
                        [Self::continuation_base(base_index + distance, previous) + offset]
                })
            })
            .sum();
        for (distance, previous) in indices.into_iter().enumerate() {
            if let Some(previous) = previous {
                let params = if bonus { CONTINUATION_BONUS } else { CONTINUATION_MALUS };
                let (base, scale, max) = params[usize::from(distance > 0)];
                let amount = (base + scale * depth as i32).min(max) * if bonus { 1 } else { -1 };
                let index =
                    Self::continuation_base(base_index + distance, previous) + offset;
                let value = &mut self.continuation_history[index];
                let gravity = if distance == 2 { *value } else { total };
                update_quiet_history_value(value, gravity, amount);
            }
        }
    }

    pub(in crate::search) fn reduction_adjustment(
        &self,
        board: &Board,
        mv: Move,
        move_context: MoveContext,
        ply: u16,
    ) -> i32 {
        let side = crate::chess::side_to_move(board);
        let history = self.history[Self::quiet_history_index(board, side, mv)];
        let moving_piece = crate::chess::piece_on(board, mv.from).unwrap_or(Piece::Pawn);
        let continuation = move_context.previous.map_or(0, |previous| {
            self.continuation_history[Self::continuation_index(
                side as usize * CONTINUATION_HISTORY_PLY_COUNT,
                previous.piece as usize,
                previous.mv.to as usize,
                moving_piece as usize,
                mv.to as usize,
            )]
        });
        let history_adjustment = (i64::from(history) * i64::from(LMR_HISTORY_WEIGHT())
            + i64::from(continuation) * i64::from(LMR_CONTINUATION_HISTORY_WEIGHT()))
            / i64::from(LMR_HISTORY_DIVISOR());
        let limit = i64::from(LMR_HISTORY_MAX_ADJUSTMENT());
        let mut adjustment = history_adjustment.clamp(-limit, limit) as i32;
        if self.killers[ordering_ply(ply)].contains(&Some(mv)) {
            adjustment += LMR_KILLER_PROTECTION();
        }
        if let Some(previous) = move_context.previous_move()
            && self.counter_moves[Self::counter_move_index(
                side as usize,
                previous.from as usize,
                previous.to as usize,
            )] == Some(mv)
        {
            adjustment += LMR_COUNTER_MOVE_PROTECTION();
        }
        adjustment
    }

    pub(in crate::search) fn capture_score(
        &self,
        side: Color,
        moving_piece: Piece,
        to: Square,
        captured_piece: Option<Piece>,
    ) -> i32 {
        let Some(captured_piece) = captured_piece else {
            return 0;
        };
        self.capture_history[Self::capture_index(
            side as usize,
            moving_piece as usize,
            to as usize,
            captured_piece as usize,
        )]
        .clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE)
    }

    pub(in crate::search) fn record_quiet_cutoff(
        &mut self,
        board: &Board,
        side: Color,
        mv: Move,
        move_context: MoveContext,
        depth: u32,
        ply: u16,
    ) {
        let side_index = side as usize;
        self.record_killer(mv, ply);
        if let Some(previous_move) = move_context.previous_move() {
            let index = Self::counter_move_index(
                side_index,
                previous_move.from as usize,
                previous_move.to as usize,
            );
            self.counter_moves[index] = Some(mv);
        }
        let bonus = (128 + 126 * depth as i32).min(2152);
        let history_index = Self::quiet_history_index(board, side, mv);
        let value = &mut self.history[history_index];
        update_quiet_history_value(value, *value, bonus);
        let moving_piece = crate::chess::piece_on(board, mv.from).unwrap_or(Piece::Pawn);
        self.update_continuation_history(side, move_context, moving_piece, mv, depth, true);
    }

    pub(in crate::search) fn record_quiet_failure(
        &mut self,
        board: &Board,
        side: Color,
        move_context: MoveContext,
        mv: Move,
        moving_piece: Piece,
        depth: u32,
    ) {
        let malus = -(132 + 130 * depth as i32).min(2076);
        let history_index = Self::quiet_history_index(board, side, mv);
        let value = &mut self.history[history_index];
        update_quiet_history_value(value, *value, malus);
        self.update_continuation_history(side, move_context, moving_piece, mv, depth, false);
    }

    pub(in crate::search) fn record_capture_cutoff(
        &mut self,
        side: Color,
        moving_piece: Piece,
        mv: Move,
        captured_piece: Option<Piece>,
        depth: u32,
    ) {
        let Some(captured_piece) = captured_piece else {
            return;
        };
        let bonus = history_bonus(depth);
        let capture_index = Self::capture_index(
            side as usize,
            moving_piece as usize,
            mv.to as usize,
            captured_piece as usize,
        );
        update_history_value(&mut self.capture_history[capture_index], bonus);
    }

    pub(in crate::search) fn record_capture_failure(
        &mut self,
        side: Color,
        mv: Move,
        moving_piece: Piece,
        captured_piece: Piece,
        depth: u32,
    ) {
        let malus = -history_malus(depth);
        let side = side as usize;
        let capture_index = Self::capture_index(
            side,
            moving_piece as usize,
            mv.to as usize,
            captured_piece as usize,
        );
        update_history_value(&mut self.capture_history[capture_index], malus);
    }

    pub(in crate::search) fn record_killer(&mut self, mv: Move, ply: u16) {
        let ply = ordering_ply(ply);
        if self.killers[ply][0] == Some(mv) {
            return;
        }
        self.killers[ply][1] = self.killers[ply][0];
        self.killers[ply][0] = Some(mv);
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::search) struct ScoredMove {
    pub(in crate::search) mv: Move,
    pub(in crate::search) score: i32,
    pub(in crate::search) ordinal: usize,
    pub(in crate::search) is_quiet: bool,
    pub(in crate::search) moving_piece: Piece,
    pub(in crate::search) captured_piece: Option<Piece>,
    pub(in crate::search) see: Option<i32>,
}

impl ScoredMove {
    #[inline]
    pub(in crate::search) fn tactical_see(&self, board: &Board) -> i32 {
        self.see.unwrap_or_else(|| {
            static_exchange_eval_for_move(board, self.mv, self.moving_piece, self.captured_piece)
        })
    }

    #[inline]
    pub(in crate::search) fn checkers(&self, board: &Board) -> BitBoard {
        move_checkers(board, self.mv, self.moving_piece, self.captured_piece)
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::search) struct CandidateMove {
    pub(in crate::search) mv: Move,
    pub(in crate::search) moving_piece: Piece,
    pub(in crate::search) captured_piece: Option<Piece>,
    pub(in crate::search) see: i16,
}

pub(in crate::search) const UNCACHED_SEE: i16 = i16::MIN;

#[inline]
pub(in crate::search) fn compact_see(see: i32) -> i16 {
    see.clamp(i32::from(i16::MIN) + 1, i32::from(i16::MAX)) as i16
}

const _: () = assert!(MAX_CANDIDATE_MOVES <= u8::MAX as usize + 1);
const _: () = assert!(std::mem::size_of::<CandidateMove>() == 8);

#[derive(Clone, Copy, Debug)]
struct QuietScoreContext {
    enemy_attacks: BitBoard,
    side: Color,
    continuation_bases: [Option<usize>; CONTINUATION_HISTORY_PLY_COUNT],
}

impl CandidateMove {
    pub(in crate::search) fn is_quiet(self) -> bool {
        !self.is_tactical()
    }

    pub(in crate::search) fn is_tactical(self) -> bool {
        self.captured_piece.is_some() || self.mv.promotion.is_some()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::search) enum MovePickerStage {
    Priority,
    GoodTactical,
    Quiet,
    BadTactical,
    Done,
}

pub(in crate::search) struct MovePicker {
    moves: ArrayVec<CandidateMove, MAX_CANDIDATE_MOVES>,
    score_heap: ArrayVec<u64, MAX_CANDIDATE_MOVES>,
    tactical_indices: ArrayVec<u8, MAX_CANDIDATE_MOVES>,
    quiet_indices: ArrayVec<u8, MAX_CANDIDATE_MOVES>,
    bad_tactical_indices: ArrayVec<u8, MAX_CANDIDATE_MOVES>,
    searched_indices: ArrayVec<u8, MAX_CANDIDATE_MOVES>,
    priority_index: Option<u8>,
    stage: MovePickerStage,
    priority_move: Option<Move>,
    side: Color,
    move_context: MoveContext,
    ply: u16,
    filter: MoveFilter,
    good_tacticals_heapified: bool,
    quiets_heapified: bool,
    bad_tacticals_heapified: bool,
}

impl MovePicker {
    pub(in crate::search) fn new() -> Self {
        Self {
            moves: ArrayVec::new(),
            score_heap: ArrayVec::new(),
            tactical_indices: ArrayVec::new(),
            quiet_indices: ArrayVec::new(),
            bad_tactical_indices: ArrayVec::new(),
            searched_indices: ArrayVec::new(),
            priority_index: None,
            stage: MovePickerStage::Done,
            priority_move: None,
            side: Color::White,
            move_context: MoveContext::default(),
            ply: 0,
            filter: MoveFilter::All,
            good_tacticals_heapified: false,
            quiets_heapified: false,
            bad_tacticals_heapified: false,
        }
    }

    pub(in crate::search) fn reset(
        &mut self,
        priority_move: Option<Move>,
        side: Color,
        move_context: MoveContext,
        ply: u16,
        filter: MoveFilter,
    ) {
        self.moves.clear();
        self.score_heap.clear();
        self.tactical_indices.clear();
        self.quiet_indices.clear();
        self.bad_tactical_indices.clear();
        self.searched_indices.clear();
        self.priority_index = None;
        self.stage = MovePickerStage::Priority;
        self.priority_move = priority_move;
        self.side = side;
        self.move_context = move_context;
        self.ply = ply;
        self.filter = filter;
        self.good_tacticals_heapified = false;
        self.quiets_heapified = false;
        self.bad_tacticals_heapified = false;
    }

    #[inline]
    pub(in crate::search) fn push_tactical(&mut self, candidate: CandidateMove) {
        self.push_classified(candidate, true);
    }

    #[inline]
    pub(in crate::search) fn push_quiet(&mut self, candidate: CandidateMove) {
        self.push_classified(candidate, false);
    }

    #[inline]
    fn push_classified(&mut self, candidate: CandidateMove, is_tactical: bool) {
        assert!(
            self.moves.len() < MAX_CANDIDATE_MOVES,
            "move picker capacity exceeded"
        );
        let index = self.moves.len();
        self.moves.push(candidate);
        let index = index as u8;
        if Some(candidate.mv) == self.priority_move && self.priority_index.is_none() {
            self.priority_index = Some(index);
        } else if is_tactical {
            self.tactical_indices.push(index);
        } else {
            self.quiet_indices.push(index);
        }
    }

    pub(in crate::search) fn get(&self, index: usize) -> CandidateMove {
        self.moves[index]
    }

    pub(in crate::search) fn get_mut(&mut self, index: usize) -> &mut CandidateMove {
        &mut self.moves[index]
    }

    pub(in crate::search) fn searched_candidates(
        &self,
    ) -> impl Iterator<Item = CandidateMove> + '_ {
        self.searched_indices
            .iter()
            .map(|&index| self.get(index as usize))
    }

    pub(in crate::search) fn next(
        &mut self,
        board: &Board,
        ordering: &MoveOrdering,
    ) -> Option<ScoredMove> {
        loop {
            match self.stage {
                MovePickerStage::Priority => {
                    self.stage = MovePickerStage::GoodTactical;
                    if let Some(index) = self.priority_index {
                        return Some(self.take_scored(index as usize, PV_MOVE_SCORE));
                    }
                }
                MovePickerStage::GoodTactical => {
                    if let Some((index, score)) = self.best_tactical(board, ordering, false) {
                        return Some(self.take_scored(index, score));
                    }
                    self.stage = MovePickerStage::Quiet;
                }
                MovePickerStage::Quiet => {
                    if self.filter == MoveFilter::All
                        && let Some((index, score)) = self.next_quiet(board, ordering)
                    {
                        return Some(self.take_scored(index, score));
                    }
                    self.stage = MovePickerStage::BadTactical;
                }
                MovePickerStage::BadTactical => {
                    if self.filter == MoveFilter::All
                        && let Some((index, score)) = self.best_tactical(board, ordering, true)
                    {
                        return Some(self.take_scored(index, score));
                    }
                    self.stage = MovePickerStage::Done;
                }
                MovePickerStage::Done => return None,
            }
        }
    }

    pub(in crate::search) fn skip_quiets(&mut self) {
        self.quiet_indices.clear();
        if self.stage == MovePickerStage::Quiet {
            self.score_heap.clear();
            self.stage = MovePickerStage::BadTactical;
        }
    }

    pub(in crate::search) fn record_searched(&mut self, index: usize) {
        self.searched_indices.push(index as u8);
    }

    pub(in crate::search) fn take_scored(&self, index: usize, score: i32) -> ScoredMove {
        let candidate = self.get(index);
        ScoredMove {
            mv: candidate.mv,
            score,
            ordinal: index,
            is_quiet: candidate.is_quiet(),
            moving_piece: candidate.moving_piece,
            captured_piece: candidate.captured_piece,
            see: (candidate.see != UNCACHED_SEE).then_some(i32::from(candidate.see)),
        }
    }

    pub(in crate::search) fn next_quiet(
        &mut self,
        board: &Board,
        ordering: &MoveOrdering,
    ) -> Option<(usize, i32)> {
        if !self.quiets_heapified {
            self.score_heap.clear();
            let context = self.quiet_score_context(board);
            for position in 0..self.quiet_indices.len() {
                let index = self.quiet_indices[position] as usize;
                let candidate = self.get(index);
                let score = Self::quiet_score_for_candidate(ordering, context, candidate);
                self.score_heap.push(score_heap_entry(index as u8, score));
            }
            self.quiet_indices.clear();
            heapify_score_entries(&mut self.score_heap);
            self.quiets_heapified = true;
        }
        pop_score_entry(&mut self.score_heap)
    }

    #[inline]
    fn quiet_score_context(&self, board: &Board) -> QuietScoreContext {
        let base = self.side as usize * CONTINUATION_HISTORY_PLY_COUNT;
        let continuations = self.move_context.continuations();
        QuietScoreContext {
            enemy_attacks: BoardParts::from_board(board).attacked_squares(!self.side),
            side: self.side,
            continuation_bases: std::array::from_fn(|distance| {
                continuations[distance].map(|previous| {
                    MoveOrdering::continuation_base(base + distance, previous)
                })
            }),
        }
    }

    #[inline]
    fn quiet_score_for_candidate(
        ordering: &MoveOrdering,
        context: QuietScoreContext,
        candidate: CandidateMove,
    ) -> i32 {
        let mv = candidate.mv;
        let move_offset = candidate.moving_piece as usize * 64 + mv.to as usize;
        let history_index = MoveOrdering::history_index(
            context.side as usize,
            context.enemy_attacks.has(mv.from) as usize,
            context.enemy_attacks.has(mv.to) as usize,
            mv.from as usize,
            mv.to as usize,
        );
        let mut score = ordering.history[history_index] * QUIET_ORDERING_WEIGHTS[0];
        for (distance, base) in context.continuation_bases.into_iter().enumerate() {
            if let Some(base) = base {
                score += ordering.continuation_history[base + move_offset]
                    * QUIET_ORDERING_WEIGHTS[distance + 1];
            }
        }
        score / 1024
    }

    pub(in crate::search) fn best_tactical(
        &mut self,
        board: &Board,
        ordering: &MoveOrdering,
        bad_tactical: bool,
    ) -> Option<(usize, i32)> {
        if bad_tactical {
            return self.best_bad_tactical(board, ordering);
        }
        if !self.good_tacticals_heapified {
            self.score_heap.clear();
            let mut position = 0;
            while position < self.tactical_indices.len() {
                let index = self.tactical_indices[position] as usize;
                let see = self.tactical_see(board, index);
                if see < 0 {
                    let index = self.tactical_indices.swap_remove(position);
                    self.bad_tactical_indices.push(index);
                    continue;
                }
                let score =
                    tactical_move_score_with_history(ordering, self.side, self.get(index), see);
                self.score_heap.push(score_heap_entry(index as u8, score));
                position += 1;
            }
            self.tactical_indices.clear();
            heapify_score_entries(&mut self.score_heap);
            self.good_tacticals_heapified = true;
        }
        pop_score_entry(&mut self.score_heap)
    }

    pub(in crate::search) fn best_bad_tactical(
        &mut self,
        board: &Board,
        ordering: &MoveOrdering,
    ) -> Option<(usize, i32)> {
        if !self.bad_tacticals_heapified {
            self.score_heap.clear();
            for position in 0..self.bad_tactical_indices.len() {
                let index = self.bad_tactical_indices[position] as usize;
                let see = self.tactical_see(board, index);
                let score =
                    tactical_move_score_with_history(ordering, self.side, self.get(index), see);
                self.score_heap.push(score_heap_entry(index as u8, score));
            }
            self.bad_tactical_indices.clear();
            heapify_score_entries(&mut self.score_heap);
            self.bad_tacticals_heapified = true;
        }
        pop_score_entry(&mut self.score_heap)
    }

    pub(in crate::search) fn tactical_see(&mut self, board: &Board, index: usize) -> i32 {
        let candidate = self.get(index);
        if candidate.see != UNCACHED_SEE {
            return i32::from(candidate.see);
        }
        let see = static_exchange_eval_for_move(
            board,
            candidate.mv,
            candidate.moving_piece,
            candidate.captured_piece,
        );
        self.get_mut(index).see = compact_see(see);
        see
    }
}

fn update_quiet_history_value(value: &mut i32, total: i32, amount: i32) {
    let amount = amount.clamp(-QUIET_HISTORY_LIMIT, QUIET_HISTORY_LIMIT);
    *value += amount - total * amount.abs() / QUIET_HISTORY_LIMIT;
}

fn heapify_score_entries(entries: &mut [u64]) {
    for root in (0..entries.len() / 2).rev() {
        sift_score_entries_down(entries, root);
    }
}

fn pop_score_entry(entries: &mut ArrayVec<u64, MAX_CANDIDATE_MOVES>) -> Option<(usize, i32)> {
    let entry = *entries.first()?;
    let replacement = entries.pop().expect("non-empty move heap must pop");
    if !entries.is_empty() {
        entries[0] = replacement;
        sift_score_entries_down(entries, 0);
    }
    Some((score_heap_index(entry) as usize, score_heap_score(entry)))
}

fn sift_score_entries_down(entries: &mut [u64], mut root: usize) {
    let entry = entries[root];
    loop {
        let left = root * 2 + 1;
        if left >= entries.len() {
            break;
        }
        let right = left + 1;
        let better_child = if right < entries.len() && entries[right] > entries[left] {
            right
        } else {
            left
        };
        if entries[better_child] <= entry {
            break;
        }
        entries[root] = entries[better_child];
        root = better_child;
    }
    entries[root] = entry;
}

#[inline]
fn score_heap_entry(index: u8, score: i32) -> u64 {
    let ordered_score = (score as u32) ^ 0x8000_0000;
    (u64::from(ordered_score) << 8) | u64::from(u8::MAX - index)
}

#[inline]
fn score_heap_index(entry: u64) -> u8 {
    u8::MAX - entry as u8
}

#[inline]
fn score_heap_score(entry: u64) -> i32 {
    (((entry >> 8) as u32) ^ 0x8000_0000) as i32
}

pub(in crate::search) fn history_bonus(depth: u32) -> i32 {
    let depth = depth.min(64);
    depth
        .saturating_mul(depth)
        .saturating_mul(16)
        .max(16)
        .min(MAX_HISTORY_SCORE as u32) as i32
}

pub(in crate::search) fn history_malus(depth: u32) -> i32 {
    (history_bonus(depth) / 2).max(16)
}

pub(in crate::search) fn update_history_value(value: &mut i32, delta: i32) {
    let delta = delta.clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE);
    let gravity = (*value as i64 * delta.abs() as i64) / MAX_HISTORY_SCORE as i64;
    *value = (*value as i64 + delta as i64 - gravity)
        .clamp(-MAX_HISTORY_SCORE as i64, MAX_HISTORY_SCORE as i64) as i32;
}

pub(in crate::search) fn decay_history_table(values: &mut [i32]) {
    for value in values {
        *value /= 2;
    }
}

pub(in crate::search) fn scaled_history_score(score: i32, divisor: i32) -> i32 {
    if divisor <= 0 { 0 } else { score / divisor }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet_move(from: Square, to: Square) -> Move {
        Move {
            from,
            to,
            promotion: None,
        }
    }

    #[test]
    fn continuation_history_combines_previous_and_same_side_contexts() {
        let previous = ContextMove::new(quiet_move(Square::E7, Square::E5), Piece::Pawn);
        let previous_same_side =
            ContextMove::new(quiet_move(Square::G1, Square::F3), Piece::Knight);
        let move_context = MoveContext {
            previous: Some(previous),
            previous_same_side: Some(previous_same_side),
            ..MoveContext::default()
        };
        let mv = quiet_move(Square::F1, Square::B5);
        let mut ordering = MoveOrdering::default();
        let move_offset = Piece::Bishop as usize * 64 + mv.to as usize;
        let previous_index = MoveOrdering::continuation_base(0, previous) + move_offset;
        let same_side_index = MoveOrdering::continuation_base(1, previous_same_side) + move_offset;
        ordering.continuation_history[previous_index] = 120;
        ordering.continuation_history[same_side_index] = 80;

        let expected = 120 * QUIET_ORDERING_WEIGHTS[1] + 80 * QUIET_ORDERING_WEIGHTS[2];
        assert_eq!(
            ordering.continuation_score(
                Color::White,
                move_context,
                Piece::Bishop,
                mv,
                [QUIET_ORDERING_WEIGHTS[1], QUIET_ORDERING_WEIGHTS[2], QUIET_ORDERING_WEIGHTS[3]]
            ),
            expected
        );
    }

    #[test]
    fn continuation_history_separates_distance_and_piece_context() {
        let one_ply = MoveOrdering::continuation_index(
            0,
            Piece::Pawn as usize,
            Square::E5 as usize,
            Piece::Bishop as usize,
            Square::B5 as usize,
        );
        let two_ply = MoveOrdering::continuation_index(
            1,
            Piece::Pawn as usize,
            Square::E5 as usize,
            Piece::Bishop as usize,
            Square::B5 as usize,
        );
        let different_piece = MoveOrdering::continuation_index(
            0,
            Piece::Knight as usize,
            Square::E5 as usize,
            Piece::Bishop as usize,
            Square::B5 as usize,
        );

        assert_ne!(one_ply, two_ply);
        assert_ne!(one_ply, different_piece);
        assert!(two_ply < CONTINUATION_HISTORY_SIZE);
    }
}

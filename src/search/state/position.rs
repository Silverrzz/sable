use crate::{
    Board, Move, Piece,
    chess::{self, BitBoard},
    nnue::Nnue,
};

use super::position_key::{PositionKey, actual_game_repetition_count, is_repetition, position_key};
use crate::search::constants::MAX_ORDERING_PLY;

pub(in crate::search) struct PositionState {
    nnue: Nnue,
    root_repetition_count: u8,
    repetition_keys: Vec<PositionKey>,
}

#[must_use]
pub(in crate::search) struct Position<'a> {
    board: Board,
    previous_board: Option<&'a Board>,
    state: &'a mut PositionState,
    repetition: bool,
    undo: bool,
}

impl PositionState {
    pub(in crate::search) fn new(board: &Board, game_history: &[PositionKey]) -> Self {
        let mut repetition_keys = Vec::with_capacity(game_history.len() + MAX_ORDERING_PLY);
        repetition_keys.extend_from_slice(game_history);
        let root_key = position_key(board);
        if repetition_keys.last() != Some(&root_key) {
            repetition_keys.push(root_key);
        }
        let root_repetition_count = actual_game_repetition_count(board, &repetition_keys);
        Self { nnue: Nnue::new(board), root_repetition_count, repetition_keys }
    }
}

impl<'a> Position<'a> {
    pub(in crate::search) fn new(board: Board, state: &'a mut PositionState) -> Self {
        Self { board, previous_board: None, state, repetition: false, undo: false }
    }

    #[inline]
    pub(in crate::search) fn board(&self) -> &Board {
        &self.board
    }

    #[inline]
    pub(in crate::search) fn previous_board(&self) -> &Board {
        self.previous_board.expect("missing previous board")
    }

    #[inline]
    pub(in crate::search) fn eval(&mut self) -> i32 {
        self.eval_with_uncertainty().score
    }

    #[inline]
    pub(in crate::search) fn eval_with_uncertainty(&mut self) -> crate::nnue::Evaluation {
        self.state.nnue.eval(&self.board)
    }

    #[inline(always)]
    pub(in crate::search) fn make_move_with_checkers(
        &mut self,
        mv: Move,
        piece: Piece,
        captured: Option<Piece>,
        checkers: Option<BitBoard>,
        prefetch: impl FnOnce(PositionKey),
    ) -> Position<'_> {
        let mut board = self.board.clone();
        chess::play_generated_move_unchecked(&mut board, mv, piece, captured, checkers);
        let key = position_key(&board);
        prefetch(key);
        let repetition = is_repetition(key, chess::halfmove_clock(&board), &self.state.repetition_keys);
        self.state.repetition_keys.push(key);
        self.state.nnue.make_move(&self.board, &board, mv, piece, captured);
        Position { board, previous_board: Some(&self.board), state: self.state, repetition, undo: true }
    }

    #[inline(always)]
    pub(in crate::search) fn make_null_move(&mut self) -> Position<'_> {
        let board = chess::null_move(&self.board).expect("cannot make a null move in check");
        Position { board, previous_board: Some(&self.board), state: self.state, repetition: self.repetition, undo: false }
    }

    #[inline]
    pub(in crate::search) fn repetition(&self) -> bool {
        self.repetition
    }

    pub(in crate::search) fn repetition_keys(&self) -> &[PositionKey] {
        &self.state.repetition_keys
    }

    pub(in crate::search) fn root_repetition_count(&self) -> u8 {
        self.state.root_repetition_count
    }
}

impl Drop for Position<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.undo {
            self.state.nnue.unmake_move();
            self.state.repetition_keys.pop().expect("missing move repetition key");
        }
    }
}

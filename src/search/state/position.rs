use crate::{
    Board, Move, Piece,
    chess::{self, BitBoard},
    nnue::Nnue,
};

use super::position_key::{PositionKey, actual_game_repetition_count, is_repetition, position_key};
use crate::search::constants::MAX_ORDERING_PLY;

#[derive(Clone)]
struct PositionState {
    board: Board,
    repetition: bool,
}

pub(in crate::search) struct Position {
    states: Vec<PositionState>,
    ply: usize,
    nnue: Nnue,
    root_repetition_count: u8,
    repetition_keys: Vec<PositionKey>,
}

impl Position {
    pub(in crate::search) fn new(board: Board, game_history: &[PositionKey]) -> Self {
        let mut repetition_keys = Vec::with_capacity(game_history.len() + MAX_ORDERING_PLY);
        repetition_keys.extend_from_slice(game_history);
        let root_key = position_key(&board);
        if repetition_keys.last() != Some(&root_key) {
            repetition_keys.push(root_key);
        }
        let root_repetition_count = actual_game_repetition_count(&board, &repetition_keys);
        let nnue = Nnue::new(&board);
        let mut states = Vec::with_capacity(MAX_ORDERING_PLY + 1);
        states.push(PositionState {
            board,
            repetition: false,
        });
        Self {
            states,
            ply: 0,
            nnue,
            root_repetition_count,
            repetition_keys,
        }
    }

    #[inline]
    pub(in crate::search) fn board(&self) -> &Board {
        &self.states[self.ply].board
    }

    #[inline]
    pub(in crate::search) fn previous_board(&self) -> &Board {
        &self.states[self.ply - 1].board
    }

    #[inline]
    pub(in crate::search) fn eval(&mut self) -> i32 {
        let board = &self.states[self.ply].board;
        self.nnue.update(board);
        self.nnue.eval(board)
    }

    #[inline]
    pub(in crate::search) fn make_move_with_checkers(
        &mut self,
        mv: Move,
        piece: Piece,
        captured: Option<Piece>,
        checkers: Option<BitBoard>,
        prefetch: impl FnOnce(PositionKey),
    ) {
        let ply = self.ply + 1;
        if ply == self.states.len() {
            self.states.push(self.states[self.ply].clone());
        } else {
            let (parents, children) = self.states.split_at_mut(ply);
            children[0].board.clone_from(&parents[self.ply].board);
        }
        let next = &mut self.states[ply];
        chess::play_generated_move_unchecked(&mut next.board, mv, piece, captured, checkers);
        let key = position_key(&next.board);
        prefetch(key);
        next.repetition = is_repetition(
            key,
            chess::halfmove_clock(&next.board),
            &self.repetition_keys,
        );
        self.repetition_keys.push(key);
        self.nnue
            .make_move(&self.states[self.ply].board, mv, piece, captured);
        self.ply = ply;
    }

    #[inline]
    pub(in crate::search) fn unmake_move(&mut self) {
        self.nnue.unmake_move();
        self.repetition_keys
            .pop()
            .expect("missing move repetition key");
        self.ply -= 1;
    }

    #[inline]
    pub(in crate::search) fn make_null_move(&mut self) {
        let board = chess::null_move(self.board()).expect("cannot make a null move in check");
        let state = PositionState {
            board,
            repetition: self.repetition(),
        };
        let ply = self.ply + 1;
        if ply == self.states.len() {
            self.states.push(state);
        } else {
            self.states[ply] = state;
        }
        self.ply = ply;
    }

    #[inline]
    pub(in crate::search) fn unmake_null_move(&mut self) {
        self.ply -= 1;
    }

    #[inline]
    pub(in crate::search) fn repetition(&self) -> bool {
        self.states[self.ply].repetition
    }

    pub(in crate::search) fn repetition_keys(&self) -> &[PositionKey] {
        &self.repetition_keys
    }

    pub(in crate::search) fn root_repetition_count(&self) -> u8 {
        self.root_repetition_count
    }
}

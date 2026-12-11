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

/// Board, NNUE and repetition state move together during search.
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
    pub(in crate::search) fn move_checkers(
        &self,
        mv: Move,
        piece: Piece,
        captured: Option<Piece>,
    ) -> BitBoard {
        crate::search::moves::see::move_checkers(self.board(), mv, piece, captured)
    }

    #[cfg(test)]
    pub(in crate::search) fn gives_check(
        &self,
        mv: Move,
        piece: Piece,
        captured: Option<Piece>,
    ) -> bool {
        !self.move_checkers(mv, piece, captured).is_empty()
    }

    #[cfg(test)]
    pub(in crate::search) fn make_move(&mut self, mv: Move, piece: Piece, captured: Option<Piece>) {
        self.make_move_with_checkers(mv, piece, captured, None, |_| {});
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::moves::board_moves::{captured_piece, en_passant_target};
    use crate::{
        nnue::Accumulator,
        search::{
            state::{
                context::{SearchContext, SearchContextConfig},
                transposition::TranspositionTable,
            },
            tree::negamax::negamax,
        },
    };
    use std::time::Instant;

    fn move_metadata(position: &Position, mv: Move) -> (Piece, Option<Piece>) {
        let board = position.board();
        let piece = chess::piece_on(board, mv.from).unwrap();
        let side = chess::side_to_move(board);
        let captured = captured_piece(board, piece, mv, en_passant_target(board, side))
            .filter(|_| !chess::colors(board, side).has(mv.to));
        (piece, captured)
    }

    fn play(position: &mut Position, mv: Move) {
        let (piece, captured) = move_metadata(position, mv);
        position.make_move(mv, piece, captured);
    }

    fn legal_moves(board: &Board) -> Vec<Move> {
        let mut moves = Vec::new();
        chess::generate_moves(board, |piece_moves| {
            moves.extend(piece_moves);
            false
        });
        moves
    }

    fn assert_fresh_eval(position: &mut Position) {
        let expected = Accumulator::from_board(position.board()).eval(position.board());
        assert_eq!(position.eval(), expected, "{}", position.board());
    }

    #[test]
    fn special_moves_restore_board_nnue_and_repetition() {
        for (fen, frc) in [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                false,
            ),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", false),
            ("4k3/8/8/8/8/8/8/RK5R w AH - 0 1", true),
            ("4k3/8/8/8/8/8/8/5RKR w FH - 0 1", true),
            ("4k3/8/8/8/8/8/8/2RK4 w C - 0 1", true),
            ("4k3/8/8/8/8/8/8/4KR2 w F - 0 1", true),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", false),
            ("1r2k3/P7/8/8/8/8/7p/4K3 w - - 0 1", false),
            ("4k3/8/8/8/8/8/7p/4K1R1 b - - 0 1", false),
        ] {
            let board = chess::board_from_fen(fen, frc).unwrap();
            let original = board.clone();
            let mut position = Position::new(board, &[]);
            let keys = position.repetition_keys().to_vec();
            let eval = position.eval();
            for mv in legal_moves(position.board()) {
                let (piece, captured) = move_metadata(&position, mv);
                let gives_check = position.gives_check(mv, piece, captured);
                play(&mut position, mv);
                assert_eq!(gives_check, !chess::checkers(position.board()).is_empty());
                assert_fresh_eval(&mut position);
                position.unmake_move();
                assert_eq!(position.board(), &original);
                assert_eq!(position.repetition_keys(), keys);
                assert!(!position.repetition());
                assert_eq!(position.eval(), eval);
            }
        }
    }

    #[test]
    fn null_search_restores_real_move_history_and_nnue() {
        let board = chess::board_from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 17 1", false).unwrap();
        let original = board.clone();
        let mut position = Position::new(board, &[]);
        let keys = position.repetition_keys().to_vec();
        let eval = position.eval();
        position.make_null_move();
        assert_eq!(position.repetition_keys(), keys);
        assert!(chess::en_passant(position.board()).is_none());
        assert_fresh_eval(&mut position);
        let null_board = position.board().clone();
        let mv = legal_moves(position.board())[0];
        play(&mut position, mv);
        assert_fresh_eval(&mut position);
        position.unmake_move();
        assert_eq!(position.board(), &null_board);
        assert_fresh_eval(&mut position);
        position.unmake_null_move();
        assert_eq!(position.board(), &original);
        assert_eq!(position.repetition_keys(), keys);
        assert_eq!(position.eval(), eval);
        assert_eq!(position.ply, 0);
    }

    #[test]
    fn repetition_detection_survives_unmake_and_supplied_game_history() {
        let mut position = Position::new(Board::default(), &[]);
        let mut history = position.repetition_keys().to_vec();
        for text in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            play(&mut position, text.parse().unwrap());
            history.push(position_key(position.board()));
        }
        assert!(position.repetition());
        let mut root = Position::new(position.board().clone(), &history);
        assert_eq!(root.root_repetition_count(), 2);
        // Root draw preferences use game history, rather than terminating as a search repetition.
        assert!(!root.repetition());
        for text in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            play(&mut root, text.parse().unwrap());
        }
        assert!(root.repetition());
        for _ in 0..4 {
            root.unmake_move();
            position.unmake_move();
        }
        assert!(!root.repetition());
        assert!(!position.repetition());
        assert_eq!(root.repetition_keys(), history);
        assert_eq!(position.repetition_keys().len(), 1);
    }

    #[test]
    fn interrupted_search_restores_the_root_position() {
        let mut position = Position::new(Board::default(), &[]);
        let original = position.board().clone();
        let eval = position.eval();
        let keys = position.repetition_keys().to_vec();
        for (limit, alpha, beta) in [
            (1, i32::MIN + 1, i32::MAX),
            (50, i32::MIN + 1, i32::MAX),
            (2_000, i32::MIN + 1, i32::MAX),
            // A low, narrow window reaches a null search before cancellation.
            (2, -3_001, -3_000),
        ] {
            let mut context = SearchContext::new(SearchContextConfig {
                started: Instant::now(),
                hard_time_ms: None,
                node_limit: Some(limit),
                soft_node_limit: None,
                stop_flag: None,
                ponder_flag: None,
                transposition_table: TranspositionTable::new(1),
                search_state: Default::default(),
            });
            context.refresh_static_eval_at_ply(&mut position, Default::default(), 0);
            assert!(
                negamax(
                    &mut position,
                    9,
                    alpha,
                    beta,
                    &[],
                    Default::default(),
                    &mut context,
                    0,
                    true,
                    None,
                )
                .is_none()
            );
            assert_eq!(position.board(), &original);
            assert_eq!(position.repetition_keys(), keys);
            assert_eq!(position.ply, 0);
            assert!(!position.repetition());
            assert_eq!(position.eval(), eval);
            assert_fresh_eval(&mut position);
        }
    }
}

use crate::{Board, Move, Piece, chess, nnue::Nnue};

use super::position_key::{PositionKey, actual_game_repetition_count, is_repetition, position_key};
use crate::search::constants::MAX_ORDERING_PLY;

#[derive(Clone)]
struct PositionState {
    board: Board,
    repetition: bool,
}

/// Board, NNUE and repetition state move together during search.
pub(in crate::search) struct Position {
    current: PositionState,
    previous_states: Vec<PositionState>,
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
        Self {
            nnue: Nnue::new(&board),
            current: PositionState {
                board,
                repetition: false,
            },
            previous_states: Vec::with_capacity(MAX_ORDERING_PLY),
            root_repetition_count,
            repetition_keys,
        }
    }

    #[inline]
    pub(in crate::search) fn board(&self) -> &Board {
        &self.current.board
    }

    #[inline]
    pub(in crate::search) fn previous_board(&self) -> &Board {
        &self
            .previous_states
            .last()
            .expect("missing previous board")
            .board
    }

    #[inline]
    pub(in crate::search) fn eval(&mut self) -> i32 {
        self.nnue.update(&self.current.board);
        self.nnue.eval(&self.current.board)
    }

    #[inline]
    pub(in crate::search) fn gives_check(
        &self,
        mv: Move,
        piece: Piece,
        captured: Option<Piece>,
    ) -> bool {
        let side = chess::side_to_move(&self.current.board);
        if piece == Piece::King && chess::colors(&self.current.board, side).has(mv.to) {
            // Castling moves both the king and rook; the SEE helper handles single-piece moves.
            let mut next = self.current.board.clone();
            chess::play_generated_move_unchecked(&mut next, mv, piece, captured);
            !chess::checkers(&next).is_empty()
        } else {
            crate::search::moves::see::move_gives_check(&self.current.board, mv, piece, captured)
        }
    }

    /// Applies a legal generated move using its cached piece and capture metadata.
    #[inline]
    pub(in crate::search) fn make_move(&mut self, mv: Move, piece: Piece, captured: Option<Piece>) {
        self.previous_states.push(self.current.clone());
        self.nnue
            .make_move(&self.current.board, mv, piece, captured);
        chess::play_generated_move_unchecked(&mut self.current.board, mv, piece, captured);
        let key = position_key(&self.current.board);
        self.current.repetition = is_repetition(
            key,
            chess::halfmove_clock(&self.current.board),
            &self.repetition_keys,
        );
        self.repetition_keys.push(key);
    }

    #[inline]
    pub(in crate::search) fn unmake_move(&mut self) {
        let previous = self
            .previous_states
            .pop()
            .expect("missing previous position");
        self.nnue.unmake_move();
        self.repetition_keys
            .pop()
            .expect("missing move repetition key");
        self.current = previous;
    }

    #[inline]
    pub(in crate::search) fn make_null_move(&mut self) {
        let next = chess::null_move(&self.current.board).expect("cannot make a null move in check");
        self.previous_states.push(self.current.clone());
        self.current.board = next;
        // Null moves leave the real-move repetition path and NNUE cursor unchanged.
    }

    #[inline]
    pub(in crate::search) fn unmake_null_move(&mut self) {
        self.current = self
            .previous_states
            .pop()
            .expect("missing previous position");
    }

    #[inline]
    pub(in crate::search) fn repetition(&self) -> bool {
        self.current.repetition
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
        assert!(position.previous_states.is_empty());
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
            assert!(position.previous_states.is_empty());
            assert!(!position.repetition());
            assert_eq!(position.eval(), eval);
            assert_fresh_eval(&mut position);
        }
    }
}

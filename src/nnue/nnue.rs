use crate::{
    Board, Color, Move, Piece, Square,
    chess::{self, File, Rank},
    search::MAX_ORDERING_PLY,
};

use super::{
    Accumulator, FeatureUpdates, KING_BUCKETS, PieceFeature,
    accumulator::{FinnyEntry, ThreatState},
    refresh_index, should_mirror,
};

#[derive(Clone, Copy)]
pub(crate) struct Evaluation {
    pub score: i32,
    pub uncertainty: Option<i32>,
}

impl Evaluation {
    #[inline]
    pub(crate) fn from_heads([low, score, high]: [i32; 3]) -> Self {
        let uncertainty = (low <= score && score <= high).then_some(high - low);
        Self { score, uncertainty }
    }

    #[inline]
    pub(crate) fn normalised_uncertainty(self) -> Option<i32> {
        const MEDIAN_SPREAD: [i32; 20] = [
            1006, 898, 810, 819, 800, 706, 597, 461, 369, 364,
            376, 420, 535, 625, 719, 873, 1090, 1208, 1235, 1287,
        ];

        let spread = self.uncertainty?;
        let x = self.score.clamp(-2304, 2559) + 2304;
        let i = (x / 256) as usize;
        let delta = MEDIAN_SPREAD[i + 1] - MEDIAN_SPREAD[i];
        let expected = MEDIAN_SPREAD[i] + ((delta * (x % 256) + 128) >> 8);
        Some(spread - expected)
    }
}

pub struct Nnue {
    stack: Vec<Accumulator>,
    finny: Box<[[FinnyEntry; KING_BUCKETS * 2]; 2]>,
    cursor: usize,
}

impl Nnue {
    #[inline]
    pub fn new(board: &Board) -> Self {
        let mut nnue = Self {
            stack: vec![Accumulator::default(); MAX_ORDERING_PLY + 1],
            finny: Box::new([[FinnyEntry::default(); KING_BUCKETS * 2]; 2]),
            cursor: 0,
        };
        nnue.reset(board, Color::White);
        nnue.reset(board, Color::Black);
        nnue.stack[0].refresh_threats(board, chess::occupied(board));
        nnue
    }

    #[inline]
    pub fn eval(&mut self, board: &Board) -> Evaluation {
        self.update(board);
        Evaluation::from_heads(self.stack[self.cursor].heads(board))
    }

    #[inline]
    fn reset(&mut self, board: &Board, perspective: Color) {
        let index = refresh_index(chess::king(board, perspective), perspective);
        let entry = &mut self.finny[perspective as usize][index];
        self.stack[self.cursor].refresh(board, perspective, entry);
    }

    #[inline]
    fn update(&mut self, board: &Board) {
        for perspective in [Color::White, Color::Black] {
            if self.stack[self.cursor].needs_refresh[perspective as usize] {
                self.reset(board, perspective);
            } else if self.stack[self.cursor].dirty[perspective as usize] {
                self.update_dirty(board, perspective);
            }
            self.update_threats(board, perspective);
        }
    }

    #[inline]
    fn update_threats(&mut self, board: &Board, pov: Color) {
        let mut start = self.cursor;
        loop {
            match self.stack[start].threat_state[pov as usize] {
                ThreatState::Ready => break,
                ThreatState::Pending => start -= 1,
                ThreatState::Refresh => {
                    self.stack[self.cursor].refresh_threats_for(board, chess::occupied(board), pov);
                    return;
                }
            }
        }
        for i in start..self.cursor {
            let [parent, child] = self.stack.get_disjoint_mut([i, i + 1]).unwrap();
            child.update_threats(parent, board, pov);
        }
    }

    #[inline]
    fn update_dirty(&mut self, board: &Board, perspective: Color) {
        let mut clean_index = None;
        for i in (0..self.cursor).rev() {
            if self.stack[i].needs_refresh[perspective as usize] {
                break;
            }

            if !self.stack[i].dirty[perspective as usize] {
                clean_index = Some(i);
                break;
            }
        }

        let king = chess::king(board, perspective);

        let Some(clean_index) = clean_index else {
            self.reset(board, perspective);
            return;
        };

        for i in clean_index..self.cursor {
            let [clean, dirty] = self.stack.get_disjoint_mut([i, i + 1]).unwrap();
            dirty.update(clean, king, perspective);
        }
    }

    #[inline]
    pub fn make_move(
        &mut self,
        board: &Board,
        next: &Board,
        mv: Move,
        piece: Piece,
        captured_piece: Option<Piece>,
    ) {
        let mut updates = FeatureUpdates::default();
        let (src, mut dest) = (mv.from, mv.to);
        let stm = chess::side_to_move(board);

        if piece == Piece::King && chess::colors(board, stm).has(dest) {
            let rank = Rank::First.relative_to(stm);
            let (king_file, rook_file) = if dest.file() as u8 > src.file() as u8 {
                (File::G, File::F)
            } else {
                (File::C, File::D)
            };
            let king_dest = Square::new(king_file, rank);
            let rook_dest = Square::new(rook_file, rank);

            updates.add = Some(PieceFeature::new(Piece::King, stm, king_dest));
            updates.add2 = Some(PieceFeature::new(Piece::Rook, stm, rook_dest));
            updates.sub = Some(PieceFeature::new(Piece::King, stm, src));
            updates.sub2 = Some(PieceFeature::new(Piece::Rook, stm, dest));

            dest = king_dest;
        } else {
            updates.add = Some(PieceFeature::new(mv.promotion.unwrap_or(piece), stm, dest));
            updates.sub = Some(PieceFeature::new(piece, stm, src));
            if let Some(captured) = captured_piece {
                let victim = if piece == Piece::Pawn && !chess::colors(board, !stm).has(dest) {
                    Square::new(dest.file(), src.rank())
                } else {
                    dest
                };
                updates.sub2 = Some(PieceFeature::new(captured, !stm, victim));
            }
        }

        self.stack[self.cursor].updates = updates;
        self.cursor += 1;
        if self.cursor == self.stack.len() {
            self.stack.push(Accumulator::default());
        }
        let [parent, child] = self.stack.get_disjoint_mut([self.cursor - 1, self.cursor]).unwrap();
        child.collect_threats(board, next, updates);
        child.dirty = [true; 2];
        child.needs_refresh = parent.needs_refresh;

        if piece == Piece::King {
            if refresh_index(src, stm) != refresh_index(dest, stm) {
                child.needs_refresh[stm as usize] = true;
            }
            if should_mirror(src) != should_mirror(dest) {
                child.threat_state[stm as usize] = ThreatState::Refresh;
            }
        }
    }

    #[inline]
    pub fn unmake_move(&mut self) {
        self.cursor -= 1;
    }
}

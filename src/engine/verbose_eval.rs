use crate::{
    Board, Color, Piece,
    evaluation::{PieceContribution, material_score_for_white},
    nnue::{Accumulator, Evaluation, OUTPUT_BUCKETS},
    pieces::ALL_PIECES,
    search::{StaticEval, StaticEvalSource},
};

#[derive(Clone, Copy, Debug)]
pub struct VerboseEvalSquare {
    pub piece: Piece,
    pub color: Color,
}

#[derive(Clone, Debug)]
pub struct VerboseEval {
    pub squares: [Option<VerboseEvalSquare>; 64],
    pub white_king_square: u8,
    pub black_king_square: u8,
    pub material_score_white_cp: i32,
    pub nnue_score_white_cp: Option<i32>,
    pub expectiles_stm_cp: Option<[i32; 3]>,
    pub selected_bucket: usize,
    pub bucket_heads_stm_cp: Option<[[i32; 3]; OUTPUT_BUCKETS]>,
    pub final_score_stm_cp: i32,
    pub side_to_move: Color,
    pub source: StaticEvalSource,
    pub piece_contributions: Vec<PieceContribution>,
}

impl VerboseEval {
    pub fn uncertainty_cp(&self) -> Option<i32> {
        Evaluation::from_heads(self.expectiles_stm_cp?).uncertainty
    }

    pub fn normalised_uncertainty_cp(&self) -> Option<i32> {
        Evaluation::from_heads(self.expectiles_stm_cp?).normalised_uncertainty()
    }
}

pub(super) fn build_verbose_eval(board: &Board, static_eval: StaticEval) -> VerboseEval {
    let squares = piece_map(board);
    let white_king_square = king_square(board, Color::White, 4);
    let black_king_square = king_square(board, Color::Black, 60);
    let material_score_white_cp = material_score_for_white(board);
    let nnue_score_white_cp = nnue_score_for_white(board, static_eval);
    let selected_bucket = Accumulator::output_bucket(board);
    let mut piece_contributions = Vec::new();
    let bucket_heads_stm_cp = nnue_score_white_cp.map(|_| {
        let accumulator = Accumulator::from_board(board);
        piece_contributions = accumulator.piece_contributions(board, static_eval.score_cp);
        std::array::from_fn(|bucket| accumulator.heads_for_bucket(board, bucket))
    });

    VerboseEval {
        squares,
        white_king_square,
        black_king_square,
        material_score_white_cp,
        nnue_score_white_cp,
        expectiles_stm_cp: bucket_heads_stm_cp.map(|heads| heads[selected_bucket]),
        selected_bucket,
        bucket_heads_stm_cp,
        final_score_stm_cp: static_eval.score_cp,
        side_to_move: crate::chess::side_to_move(board),
        source: static_eval.source,
        piece_contributions,
    }
}

fn piece_map(board: &Board) -> [Option<VerboseEvalSquare>; 64] {
    let mut squares = [None; 64];
    for piece in ALL_PIECES {
        for color in [Color::White, Color::Black] {
            for sq in crate::chess::colored_pieces(board, color, piece) {
                squares[sq as usize] = Some(VerboseEvalSquare { piece, color });
            }
        }
    }
    squares
}

fn king_square(board: &Board, color: Color, fallback: u8) -> u8 {
    crate::chess::colored_pieces(board, color, Piece::King)
        .into_iter()
        .next()
        .map(|sq| sq as u8)
        .unwrap_or(fallback)
}

fn nnue_score_for_white(board: &Board, static_eval: StaticEval) -> Option<i32> {
    if static_eval.source != StaticEvalSource::Nnue {
        return None;
    }
    Some(match crate::chess::side_to_move(board) {
        Color::White => static_eval.score_cp,
        Color::Black => -static_eval.score_cp,
    })
}

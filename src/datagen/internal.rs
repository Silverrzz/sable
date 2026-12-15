use anyhow::{Context, Result, ensure};
use sable_engine::{Engine, Move, SearchLimits, SearchRequest};
use std::{
    fs::OpenOptions,
    io::{self, BufWriter, IsTerminal, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};
use viriformat::{
    chess::{
        board::{Board, DrawType, GameOutcome, WinType},
        chessmove::{Move as PackedMove, MoveFlags},
        piece::{Colour, PieceType},
        types::Square,
    },
    dataformat::Game,
};

use super::genfens::{PlyRange, SplitMix64, generate_opening, load_start_positions, parse_ply_range};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 5000, value_parser = clap::value_parser!(u64).range(1..), help = "Soft nodes per move (hard limit: 10x)")]
    nodes: u64,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    threads: u32,
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    games: Option<u64>,
    #[arg(long, default_value_t = rand::random::<u64>(), hide_default_value = true, help = "Run seed (random by default)")]
    seed: u64,
    #[arg(long, default_value = "dfrc", help = "Opening source: dfrc, none, or a FEN/EPD file")]
    book: String,
    #[arg(long, default_value = "8-9")]
    plies: String,
    #[arg(long, default_value_t = 200, help = "Maximum absolute raw opening score")]
    max_opening_score: u32,
}

pub(crate) fn run(args: Args) -> Result<()> {
    viriformat::chess::CHESS960.store(true, Relaxed);
    let starts = load_start_positions(&args.book)?;
    let plies = parse_ply_range(&args.plies)?;
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.output)
        .with_context(|| format!("failed to open {}", args.output.display()))?;
    let mut output = BufWriter::new(file);
    eprintln!("Seed {} | {} random plies | max opening score ±{}", args.seed, args.plies, args.max_opening_score);
    let shared = Shared::default();
    let mut progress = Progress::new(args.threads);
    thread::scope(|scope| {
        let (tx, rx) = mpsc::sync_channel(args.threads as usize);
        for _ in 0..args.threads {
            let tx = tx.clone();
            let (args, starts, shared) = (&args, &starts, &shared);
            scope.spawn(move || {
                if let Err(error) = worker(args, starts, plies, shared, &tx) {
                    shared.stop.store(true, Relaxed);
                    let _ = tx.send(Err(error));
                }
            });
        }
        drop(tx);
        let result = (|| -> Result<()> {
            loop {
                match rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(game) => {
                        let game = game?;
                        game.serialise_into(&mut output)?;
                        output.flush()?;
                        progress.games += 1;
                        progress.saved += game.len() as u64;
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
                progress.update(&shared, false)?;
            }
            Ok(())
        })();
        shared.stop.store(true, Relaxed);
        drop(rx);
        progress.update(&shared, true)?;
        result
    })
}

#[derive(Default)]
struct Shared {
    next_game: AtomicU64,
    rejected: AtomicU64,
    positions: AtomicU64,
    nodes: AtomicU64,
    stop: AtomicBool,
}

fn worker(
    args: &Args,
    starts: &[String],
    plies: PlyRange,
    shared: &Shared,
    output: &SyncSender<Result<Game>>,
) -> Result<()> {
    let request = SearchRequest {
        limits: SearchLimits {
            soft_nodes: Some(args.nodes),
            hard_nodes: Some(args.nodes.saturating_mul(10)),
            ..Default::default()
        },
        ..Default::default()
    };
    while !shared.stop.load(Relaxed) {
        let index = shared.next_game.fetch_add(1, Relaxed);
        if args.games.is_some_and(|games| index >= games) {
            break;
        }
        let mut rng = SplitMix64::for_game(args.seed, index);
        let (mut board, mut searchers, mut result) = loop {
            if shared.stop.load(Relaxed) {
                return Ok(());
            }
            let mut first = Engine::default();
            let fen = shredder_fen(&generate_opening(starts, plies, &mut rng, &mut first)?);
            let mut board = Board::new();
            board.set_from_fen(&fen)?;
            if board.outcome() != GameOutcome::Ongoing {
                shared.rejected.fetch_add(1, Relaxed);
                continue;
            }
            first.set_option("UCI_Chess960", Some("true"))?;
            first.set_fen_with_moves(&fen, &[])?;
            let result = first.search(&request)?;
            if result.info.score_cp.unsigned_abs() > args.max_opening_score {
                shared.nodes.fetch_add(result.info.nodes, Relaxed);
                shared.rejected.fetch_add(1, Relaxed);
                continue;
            }
            let mut second = Engine::default();
            second.set_option("UCI_Chess960", Some("true"))?;
            second.set_fen_with_moves(&fen, &[])?;
            let mut searchers = [first, second];
            searchers.swap(0, board.turn() as usize);
            break (board, searchers, result);
        };
        let mut game = Game::new(&board);
        let mut adjudication = Adjudication::default();

        loop {
            let side = board.turn();
            let mv = result.best_move
                .context("search returned no move in an ongoing game")?;
            let score = if side == Colour::White {
                result.info.score_cp
            } else {
                -result.info.score_cp
            };
            let packed = pack_move(&board, mv);
            ensure!(
                board.make_move_simple(packed),
                "search returned an illegal move: {mv}"
            );
            for searcher in &mut searchers {
                searcher.play_move(mv);
            }
            game.add_move(packed, score.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
            shared.positions.fetch_add(1, Relaxed);
            shared.nodes.fetch_add(result.info.nodes, Relaxed);
            let uci_score = crate::uci::normalize_uci_cp(score);
            let outcome = adjudication.update(&mut board, uci_score, game.len());
            if outcome != GameOutcome::Ongoing {
                game.set_outcome(outcome);
                break;
            }
            if shared.stop.load(Relaxed) {
                return Ok(());
            }
            result = searchers[board.turn() as usize].search(&request)?;
        }

        if output.send(Ok(game)).is_err() {
            break;
        }
    }
    Ok(())
}

fn shredder_fen(fen: &str) -> String {
    let mut fields = fen.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
    fields[2] = fields[2].chars()
        .map(|right| match right {
            'K' => 'H',
            'Q' => 'A',
            'k' => 'h',
            'q' => 'a',
            other => other,
        })
        .collect();
    fields.join(" ")
}

struct Progress {
    started: Instant,
    updated: Instant,
    previous_positions: u64,
    games: u64,
    saved: u64,
    threads: u32,
    terminal: bool,
}

impl Progress {
    fn new(threads: u32) -> Self {
        let now = Instant::now();
        Self {
            started: now,
            updated: now,
            previous_positions: 0,
            games: 0,
            saved: 0,
            threads,
            terminal: io::stderr().is_terminal(),
        }
    }

    fn update(&mut self, shared: &Shared, finished: bool) -> Result<()> {
        let now = Instant::now();
        let interval = now.duration_since(self.updated).as_secs_f64();
        if !finished && interval < 1.0 {
            return Ok(());
        }
        let elapsed = now.duration_since(self.started).as_secs_f64();
        let positions = shared.positions.load(Relaxed);
        let current = (positions - self.previous_positions) as f64 / interval.max(0.001);
        let average = positions as f64 / elapsed.max(0.001);
        let nps = shared.nodes.load(Relaxed) as f64 / elapsed.max(0.001);
        let length = self.saved as f64 / self.games.max(1) as f64;
        let seconds = elapsed as u64;
        let mut stderr = io::stderr().lock();
        if self.terminal {
            write!(stderr, "\r\x1b[2K")?;
        }
        write!(stderr,
            "{:02}:{:02}:{:02} | {} workers | {} games | {} rejected | {} positions ({} saved) | {:.0} pos/s | avg {:.0} pos/s | {:.0} nodes/s | {:.1} pos/game",
            seconds / 3600, seconds / 60 % 60, seconds % 60,
            self.threads, self.games, shared.rejected.load(Relaxed), positions, self.saved, current, average, nps, length,
        )?;
        if finished || !self.terminal {
            writeln!(stderr)?;
        }
        stderr.flush()?;
        self.updated = now;
        self.previous_positions = positions;
        Ok(())
    }
}

fn pack_move(board: &Board, mv: Move) -> PackedMove {
    let from = Square::new(mv.from as u8).unwrap();
    let to = Square::new(mv.to as u8).unwrap();
    if let Some(promotion) = mv.promotion {
        let piece = match promotion {
            sable_engine::Piece::Knight => PieceType::Knight,
            sable_engine::Piece::Bishop => PieceType::Bishop,
            sable_engine::Piece::Rook => PieceType::Rook,
            sable_engine::Piece::Queen => PieceType::Queen,
            _ => unreachable!(),
        };
        return PackedMove::new_with_promo(from, to, piece);
    }
    let piece = board.piece_at(from).unwrap();
    if board.piece_at(to).is_some_and(|target| target.colour() == piece.colour()) {
        PackedMove::new_with_flags(from, to, MoveFlags::Castle)
    } else if piece.piece_type() == PieceType::Pawn && board.ep_sq() == Some(to) {
        PackedMove::new_with_flags(from, to, MoveFlags::EnPassant)
    } else {
        PackedMove::new(from, to)
    }
}

#[derive(Default)]
struct Adjudication {
    draws: u8,
    wins: i8,
}

impl Adjudication {
    fn update(&mut self, board: &mut Board, score: i32, plies: usize) -> GameOutcome {
        let outcome = board.outcome();
        if outcome != GameOutcome::Ongoing {
            return outcome;
        }
        self.draws = if board.full_move_number() >= 40 && score.abs() <= 10 {
            self.draws + 1
        } else {
            0
        };
        let winner = if score >= 800 { 1 } else if score <= -800 { -1 } else { 0 };
        self.wins = if winner == 0 {
            0
        } else if self.wins.signum() == winner {
            self.wins + winner
        } else {
            winner
        };
        if self.wins >= 6 {
            GameOutcome::WhiteWin(WinType::Adjudication)
        } else if self.wins <= -6 {
            GameOutcome::BlackWin(WinType::Adjudication)
        } else if self.draws >= 8 || plies >= Game::MAX_SPLATTABLE_GAME_SIZE {
            GameOutcome::Draw(DrawType::Adjudication)
        } else {
            GameOutcome::Ongoing
        }
    }
}

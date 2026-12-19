use anyhow::{Context, Result, ensure};
use sable_engine::{Engine, Move, SearchLimits, SearchRequest, SearchResult};
use std::{
    fs::OpenOptions,
    io::{self, IsTerminal, Write},
    path::PathBuf,
    sync::{
        Mutex,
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
use super::sampling::{BINS, Histogram, Sampler, Seed, bin};

const MAX_BRANCH_LOSS: i32 = 200;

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
    #[arg(long, default_value_t = 200, help = "Maximum absolute raw score for standard openings")]
    max_opening_score: u32,
    #[arg(long, default_value_t = 1000, help = "Maximum absolute raw score for adaptive openings and branches")]
    max_adaptive_score: u32,
}

enum Source {
    Standard,
    Adaptive,
    Branch { parent: u64, ply: usize, alternative: Move },
}

struct Completed {
    game: Game,
    counts: Histogram,
    seed: Option<Seed>,
    source: Source,
}

pub(crate) fn run(args: Args) -> Result<()> {
    viriformat::chess::CHESS960.store(true, Relaxed);
    let starts = load_start_positions(&args.book)?;
    let plies = parse_ply_range(&args.plies)?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.output)
        .with_context(|| format!("failed to open {}", args.output.display()))?;
    let mut offset = file.metadata()?.len();
    let mut bytes = Vec::new();
    let mut lineage = if args.book.eq_ignore_ascii_case("dfrc") {
        let mut path = args.output.as_os_str().to_owned();
        path.push(".branches.csv");
        let mut csv = OpenOptions::new().create(true).append(true).open(path)?;
        if csv.metadata()?.len() == 0 {
            writeln!(csv, "child_offset,parent_offset,shared_plies,alternative")?;
        }
        Some(csv)
    } else {
        None
    };
    let mut pool_rng = SplitMix64::new(args.seed);
    eprintln!("Seed {} | {} random plies | raw opening caps ±{} standard, ±{} adaptive", args.seed, args.plies, args.max_opening_score, args.max_adaptive_score);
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
                    Ok(completed) => {
                        let Completed { game, counts, seed, source } = completed?;
                        bytes.clear();
                        game.serialise_into(&mut bytes)?;
                        file.write_all(&bytes)?;
                        match source {
                            Source::Branch { parent, ply, alternative } => {
                                let row = format!("{offset},{parent},{ply},{alternative}\n");
                                lineage.as_mut().context("missing DFRC branch log")?.write_all(row.as_bytes())?;
                                progress.branches += 1;
                            }
                            Source::Adaptive => progress.adaptive += 1,
                            Source::Standard => {}
                        }
                        shared.sampler.lock().unwrap().record(counts, seed, offset, &mut pool_rng);
                        offset += bytes.len() as u64;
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
    sampler: Mutex<Sampler>,
    next_game: AtomicU64,
    rejected: AtomicU64,
    positions: AtomicU64,
    nodes: AtomicU64,
    stop: AtomicBool,
}

struct Start {
    board: Board,
    searchers: [Engine; 2],
    result: SearchResult,
    fen: String,
    source: Source,
}

fn engine(fen: &str) -> Result<Engine> {
    let mut engine = Engine::default();
    engine.set_option("UCI_Chess960", Some("true"))?;
    engine.set_fen_with_moves(fen, &[])?;
    Ok(engine)
}

fn play(board: &mut Board, searchers: &mut [Engine; 2], mv: Move, packed: PackedMove) -> Result<()> {
    ensure!(board.make_move_simple(packed), "illegal move: {mv}");
    for searcher in searchers {
        searcher.play_move(mv);
    }
    Ok(())
}

fn branch_start(
    (parent, seed): (u64, Seed),
    request: &SearchRequest,
    shared: &Shared,
    rng: &mut SplitMix64,
    weights: &[f64; BINS],
    cap: u32,
) -> Result<Option<Start>> {
    let mut board = Board::new();
    board.set_from_fen(&seed.fen)?;
    let mut searchers = [engine(&seed.fen)?, engine(&seed.fen)?];
    for &mv in &seed.prefix {
        let packed = pack_move(&board, mv);
        play(&mut board, &mut searchers, mv, packed)?;
    }
    ensure!(board.zobrist_key() == seed.key, "branch position mismatch");
    let mover = &searchers[board.turn() as usize];
    let mut alternatives = request.clone();
    alternatives.search_moves = mover.legal_moves().into_iter()
        .filter(|&mv| mv != seed.original && rng.index(4) != 0)
        .map(|mv| mover.format_uci_move(mv))
        .collect();
    if alternatives.search_moves.is_empty() {
        return Ok(None);
    }
    let choice = mover.search(&alternatives)?;
    shared.nodes.fetch_add(choice.info.nodes, Relaxed);
    let Some(mv) = choice.best_move else { return Ok(None) };
    if mv == seed.original || choice.info.score_cp < seed.score - MAX_BRANCH_LOSS {
        return Ok(None);
    }
    let packed = pack_move(&board, mv);
    play(&mut board, &mut searchers, mv, packed)?;
    if board.outcome() != GameOutcome::Ongoing {
        return Ok(None);
    }
    let result = searchers[board.turn() as usize].search(request)?;
    let score = result.info.score_cp;
    if score.unsigned_abs() > cap || -score < seed.score - MAX_BRANCH_LOSS
        || rng.fraction() >= weights[bin(score)].max(0.04)
        || !shared.sampler.lock().unwrap().remember(board.zobrist_key())
    {
        shared.nodes.fetch_add(result.info.nodes, Relaxed);
        return Ok(None);
    }
    let source = Source::Branch { parent, ply: seed.prefix.len(), alternative: mv };
    Ok(Some(Start { board, searchers, result, fen: seed.fen, source }))
}

fn worker(
    args: &Args,
    starts: &[String],
    plies: PlyRange,
    shared: &Shared,
    output: &SyncSender<Result<Completed>>,
) -> Result<()> {
    let request = SearchRequest {
        limits: SearchLimits {
            soft_nodes: Some(args.nodes),
            hard_nodes: Some(args.nodes.saturating_mul(10)),
            ..Default::default()
        },
        ..Default::default()
    };
    let dfrc = args.book.eq_ignore_ascii_case("dfrc");
    while !shared.stop.load(Relaxed) {
        let index = shared.next_game.fetch_add(1, Relaxed);
        if args.games.is_some_and(|games| index >= games) {
            break;
        }
        let mut rng = SplitMix64::for_game(args.seed, index);
        let weights = shared.sampler.lock().unwrap().weights();
        let mut branch_attempts = if dfrc { 3 } else { 0 };
        let adaptive = dfrc && rng.index(85) >= 3;
        let cap = if adaptive { args.max_adaptive_score } else { args.max_opening_score };
        let mut attempts = 0;
        let Start { mut board, mut searchers, mut result, fen, source } = loop {
            if shared.stop.load(Relaxed) {
                return Ok(());
            }
            if branch_attempts > 0 {
                let parent = shared.sampler.lock().unwrap().take_parent(index + 1, &mut rng);
                if let Some(parent) = parent {
                    if let Some(start) = branch_start(parent, &request, shared, &mut rng, &weights, args.max_adaptive_score)? {
                        break start;
                    }
                    shared.sampler.lock().unwrap().decline_branch();
                    shared.rejected.fetch_add(1, Relaxed);
                    branch_attempts -= 1;
                    continue;
                }
                branch_attempts = 0;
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
            let score = result.info.score_cp;
            let mut accepted = score.unsigned_abs() <= cap;
            if accepted && adaptive {
                attempts += 1;
                let quiet = result.best_move.is_some_and(|mv| !board.is_tactical(pack_move(&board, mv)));
                accepted = attempts >= 64 || shared.sampler.lock().unwrap().accept(score, cap, quiet, &mut rng);
            }
            if !accepted {
                shared.nodes.fetch_add(result.info.nodes, Relaxed);
                shared.rejected.fetch_add(1, Relaxed);
                continue;
            }
            let mut searchers = [first, engine(&fen)?];
            searchers.swap(0, board.turn() as usize);
            let source = if adaptive { Source::Adaptive } else { Source::Standard };
            break Start { board, searchers, result, fen, source };
        };
        let can_branch = dfrc && !matches!(source, Source::Branch { .. });
        let mut game = Game::new(&board);
        let mut adjudication = Adjudication::default();
        let mut counts: Histogram = [0; BINS];
        let mut prefix = Vec::with_capacity(if can_branch { 80 } else { 0 });
        let mut candidate = None;
        let mut weight_sum = 0.0;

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
            let raw = result.info.score_cp;
            if !board.is_tactical(packed) {
                let i = bin(raw);
                counts[i] += 1;
                if can_branch && (20..80).contains(&game.len()) && !board.in_check()
                    && (200..=args.max_adaptive_score).contains(&raw.unsigned_abs()) && weights[i] >= 1.0
                {
                    weight_sum += weights[i];
                    if rng.fraction() * weight_sum < weights[i] {
                        candidate = Some((game.len(), board.zobrist_key(), raw, mv));
                    }
                }
            }
            if can_branch && game.len() < 80 {
                prefix.push(mv);
            }
            play(&mut board, &mut searchers, mv, packed)?;
            game.add_move(packed, score.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
            shared.positions.fetch_add(1, Relaxed);
            shared.nodes.fetch_add(result.info.nodes, Relaxed);
            let outcome = adjudication.update(&mut board, score, game.len());
            if outcome != GameOutcome::Ongoing {
                game.set_outcome(outcome);
                break;
            }
            if shared.stop.load(Relaxed) {
                return Ok(());
            }
            result = searchers[board.turn() as usize].search(&request)?;
            if board.full_move_number() >= 20 && score.abs() <= 95 && result.info.score_cp == 0 {
                shared.nodes.fetch_add(result.info.nodes, Relaxed);
                game.set_outcome(GameOutcome::Draw(DrawType::Adjudication));
                break;
            }
        }

        let seed = candidate.map(|(ply, key, score, original)| {
            prefix.truncate(ply);
            Seed { key, fen, prefix, original, score }
        });
        if output.send(Ok(Completed { game, counts, seed, source })).is_err() {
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
    branches: u64,
    adaptive: u64,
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
            branches: 0,
            adaptive: 0,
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
            "{:02}:{:02}:{:02} | {} workers | {} games ({} standard, {} adaptive, {} branches) | {} rejected | {} positions ({} saved) | {:.0} pos/s | avg {:.0} pos/s | {:.0} nodes/s | {:.1} pos/game",
            seconds / 3600, seconds / 60 % 60, seconds % 60,
            self.threads, self.games, self.games - self.adaptive - self.branches, self.adaptive, self.branches,
            shared.rejected.load(Relaxed), positions, self.saved, current, average, nps, length,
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
    fast_wins: i8,
}

impl Adjudication {
    fn streak(previous: i8, score: i32, threshold: i32) -> i8 {
        let winner = score.signum() as i8;
        if score.abs() < threshold {
            0
        } else if previous.signum() == winner {
            previous + winner
        } else {
            winner
        }
    }

    fn update(&mut self, board: &mut Board, score: i32, plies: usize) -> GameOutcome {
        let outcome = board.outcome();
        if outcome != GameOutcome::Ongoing {
            return outcome;
        }
        self.draws = if score.abs() <= 10 { self.draws.saturating_add(1) } else { 0 };
        self.wins = Self::streak(self.wins, score, 1080);
        self.fast_wins = Self::streak(self.fast_wins, score, 1500);
        if self.wins >= 12 || self.fast_wins >= 7 {
            GameOutcome::WhiteWin(WinType::Adjudication)
        } else if self.wins <= -12 || self.fast_wins <= -7 {
            GameOutcome::BlackWin(WinType::Adjudication)
        } else if (board.full_move_number() >= 38 && self.draws >= 6) || plies >= Game::MAX_SPLATTABLE_GAME_SIZE {
            GameOutcome::Draw(DrawType::Adjudication)
        } else {
            GameOutcome::Ongoing
        }
    }
}

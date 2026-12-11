mod datagen;
mod uci;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use sable_engine::{
    Engine, SearchLimits, SearchRequest, embedded_eval_hash, embedded_eval_label,
    has_embedded_eval, runtime_simd_backend, spsa_parameters,
};
use std::env;
use std::io::{self, Write};
use std::time::Instant;

const BENCH_DEPTH: u32 = 15;
const BENCH_POSITIONS: [&str; 20] = [
    "startpos", // Opening position.
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // Kiwipete: castling, pins, and tactics.
    "4rrk1/p1pb1ppp/1p1p1n2/8/2PP4/2N1P1P1/PP3PBP/R2R2K1 w - - 0 1", // Quiet queenless middlegame.
    "2r2rk1/pp3ppp/2n1bn2/q2p4/3P4/2P1PN2/PP1NBPPP/R2Q1RK1 w - - 0 10", // Isolated queen and central tension.
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", // Rook ending with passed pawns.
    "2k4r/8/5p2/p2p1P2/P2P4/P7/8/4K1R1 w - - 0 1", // Opposed rooks and a fixed pawn chain.
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", // Promotions, castling, and exposed kings.
    "rnbq1k1r/pp1Pbppp/2p2n2/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", // Invasion on the seventh rank.
    "r4rk1/1pp1qppp/p1np1n2/8/2B1P1b1/2NP1N2/PPP1QPPP/R1B2RK1 w - - 0 10", // Tactical development position.
    "r1bq1rk1/pp2bppp/2np1n2/2p1p3/4P3/2NP1NP1/PPP2PBP/R1BQ1RK1 w - - 0 9", // Open Sicilian structure.
    "r2q1rk1/ppp2ppp/2npbn2/8/2BPP3/2N2Q1P/PPP2PP1/2KR3R w - - 0 12", // Opposite-side king attack.
    "r3r1k1/ppp2ppp/2np1n2/8/2B1P3/2N2P2/PPP3PP/R1B1R1K1 w - - 0 15", // Queenless minor-piece middlegame.
    "8/5pk1/6p1/3Q4/8/6P1/5PK1/8 b - - 0 1", // Queen ending, black to move.
    "8/4k3/3pp3/8/8/3PP3/4K3/R7 w - - 0 1",  // Rook versus connected pawns.
    "8/5pk1/3p2p1/2pP4/2P1P3/4BN2/5PK1/6b1 w - - 0 1", // Mixed-minor-piece ending.
    "8/1P4k1/8/8/8/8/5pK1/8 w - - 0 1",      // Mutual promotion race.
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",     // Legal en-passant opportunity.
    "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1",       // Side to move begins in check.
    "8/8/8/3k4/3P4/3K4/8/8 b - - 0 1",       // Pawn zugzwang.
    "8/1p3pk1/p2p2p1/P2Pp2p/1P2P2P/5PP1/6K1/8 w - - 0 1", // Locked pawn fortress.
];

#[derive(Parser, Debug)]
#[command(author, version, about = "Sable chess engine")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    Uci,
    Datagen(datagen::internal::Args),
    Perft {
        #[arg(long, default_value_t = 5)]
        depth: u32,
        #[arg(long)]
        fen: Option<String>,
    },
    Bench,
    /// Run bench repeatedly with an inline progress display
    Vbench {
        /// Number of benchmark runs
        #[arg(long, default_value_t = 15)]
        count: usize,
    },
    Bmt5k,
    Spsa,
    Version,
}

fn main() -> Result<()> {
    if let Some(commands) = protocol_script_commands() {
        return run_protocol_script(commands);
    }

    let cli = Cli::parse();
    match cli.command.unwrap_or_else(command_from_env) {
        Command::Uci => uci::run_uci_loop(),
        Command::Datagen(args) => datagen::internal::run(args),
        Command::Perft { depth, fen } => run_perft(depth, fen),
        Command::Bench => run_bench(),
        Command::Vbench { count } => run_verbose_bench(count),
        Command::Bmt5k => run_bmt5k(),
        Command::Spsa => {
            print_spsa_parameters();
            Ok(())
        }
        Command::Version => {
            print_version_info();
            Ok(())
        }
    }
}

fn print_spsa_parameters() {
    let output = spsa_parameters()
        .into_iter()
        .map(|parameter| {
            format!(
                "{}, int, {}, {}, {}, {}, {}",
                parameter.name,
                parameter.value,
                parameter.min,
                parameter.max,
                parameter.c_end,
                parameter.r_end,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    print!("{output}");
}

fn protocol_script_commands() -> Option<Vec<String>> {
    let commands = env::args().skip(1).collect::<Vec<_>>();
    if commands
        .iter()
        .any(|command| is_protocol_script_command(command.trim()))
    {
        Some(commands)
    } else {
        None
    }
}

fn is_protocol_script_command(command: &str) -> bool {
    command == "quit"
        || command == "isready"
        || command.starts_with("setoption ")
        || command.starts_with("genfens ")
}

fn run_protocol_script(commands: Vec<String>) -> Result<()> {
    let mut engine = Engine::default();
    for command in commands {
        let command = command.trim();
        if command.is_empty() {
            continue;
        }
        if command == "quit" {
            break;
        }
        if command == "isready" {
            println!("readyok");
            continue;
        }
        if command.starts_with("setoption ") {
            apply_script_setoption(command, &mut engine)?;
            continue;
        }
        if command.starts_with("genfens ") {
            datagen::genfens::run_command(command, &mut engine)?;
            continue;
        }
        bail!("unsupported protocol script command: {command}");
    }
    Ok(())
}

fn apply_script_setoption(command: &str, engine: &mut Engine) -> Result<()> {
    let rest = command
        .strip_prefix("setoption ")
        .context("malformed setoption command")?;
    let (name, value) = parse_script_setoption(rest)?;
    engine
        .set_option(&name, value.as_deref())
        .with_context(|| format!("failed to apply setoption: {name}"))?;
    Ok(())
}

fn parse_script_setoption(rest: &str) -> Result<(String, Option<String>)> {
    let rest = rest
        .strip_prefix("name ")
        .context("setoption command is missing name")?;
    let Some((name, value)) = rest.split_once(" value ") else {
        return Ok((rest.trim().to_owned(), None));
    };
    let name = name.trim();
    if name.is_empty() {
        bail!("setoption command has an empty name");
    }
    Ok((name.to_owned(), Some(value.trim().to_owned())))
}

fn command_from_env() -> Command {
    match env::var("SABLE_MODE")
        .unwrap_or_else(|_| "uci".to_owned())
        .to_lowercase()
        .as_str()
    {
        "perft" => Command::Perft {
            depth: 5,
            fen: None,
        },
        "bench" => Command::Bench,
        "vbench" => Command::Vbench { count: 15 },
        "bmt5k" => Command::Bmt5k,
        "version" => Command::Version,
        _ => Command::Uci,
    }
}

fn print_version_info() {
    let release_id = option_env!("SABLE_RELEASE_ID").unwrap_or("dev");
    let git_commit = option_env!("SABLE_GIT_COMMIT").unwrap_or("unknown");
    let target = option_env!("TARGET").unwrap_or(std::env::consts::ARCH);
    let profile = option_env!("PROFILE").unwrap_or("unknown");
    let engine = Engine::default();
    let default_eval = if has_embedded_eval() {
        embedded_eval_label().unwrap_or("embedded")
    } else {
        "none"
    };
    let embedded_eval_hash = embedded_eval_hash().unwrap_or("none");
    let embedded_eval_arch = engine
        .loaded_nnue_architecture_id()
        .map(|id| id.as_str())
        .unwrap_or("none");
    println!("name=Sable");
    println!("pkg_version={}", env!("CARGO_PKG_VERSION"));
    println!("release_id={release_id}");
    println!("git_commit={git_commit}");
    println!("target={target}");
    println!("profile={profile}");
    println!(
        "embedded_eval={}",
        if has_embedded_eval() { "true" } else { "false" }
    );
    println!("embedded_eval_hash={embedded_eval_hash}");
    println!("embedded_eval_arch={embedded_eval_arch}");
    println!("default_eval_source={default_eval}");
    println!("simd_backend={}", runtime_simd_backend());
}

fn nodes_per_second(nodes: u64, elapsed_ms: u64) -> u64 {
    nodes
        .saturating_mul(1000)
        .checked_div(elapsed_ms)
        .unwrap_or(0)
}

fn run_perft(depth: u32, fen: Option<String>) -> Result<()> {
    let mut engine = Engine::default();
    if let Some(fen) = fen {
        engine.set_fen_with_moves(&fen, &[])?;
    }
    let start = Instant::now();
    let nodes = engine.perft(depth);
    let elapsed_ms = start.elapsed().as_millis() as u64;
    let nps = nodes_per_second(nodes, elapsed_ms);
    println!("perft depth={depth} nodes={nodes} time_ms={elapsed_ms} nps={nps}");
    Ok(())
}

fn run_bench() -> Result<()> {
    let result = run_bench_once()?;
    println!(
        "bench depth={BENCH_DEPTH} positions={} simd_backend={} eval_arch={} eval_file={}",
        BENCH_POSITIONS.len(),
        runtime_simd_backend(),
        result.eval_arch,
        result.eval_file,
    );
    println!(
        "{} nodes {} nps search_ms={} setup_ms={}",
        result.nodes,
        result.nps(),
        result.search_ms,
        result.setup_ms,
    );
    Ok(())
}

struct BenchResult {
    nodes: u64,
    search_ms: u64,
    setup_ms: u64,
    eval_arch: String,
    eval_file: String,
}

impl BenchResult {
    fn nps(&self) -> u64 {
        nodes_per_second(self.nodes, self.search_ms)
    }
}

fn run_bench_once() -> Result<BenchResult> {
    let request = SearchRequest {
        limits: SearchLimits {
            depth: Some(BENCH_DEPTH),
            ..Default::default()
        },
        ..Default::default()
    };

    let mut engine = Engine::default();
    let eval_arch = engine
        .active_nnue_architecture_id()
        .map(|id| id.as_str())
        .unwrap_or("none");
    let eval_file = embedded_eval_label().unwrap_or("embedded").to_owned();

    let mut total_nodes = 0_u64;
    let mut total_search_ms = 0_u64;
    let start_setup = Instant::now();
    for position in BENCH_POSITIONS {
        engine.reset();
        if position == "startpos" {
            engine.set_startpos_with_moves(&[])?;
        } else {
            engine.set_fen_with_moves(position, &[])?;
        }
        let start_search = Instant::now();
        let result = engine.search(&request)?;
        let search_ms = start_search.elapsed().as_millis() as u64;
        let nodes = result.info.nodes;
        total_nodes = total_nodes.saturating_add(nodes);
        total_search_ms = total_search_ms.saturating_add(search_ms);
    }
    let total_elapsed_ms = start_setup.elapsed().as_millis() as u64;
    let setup_ms = total_elapsed_ms.saturating_sub(total_search_ms);
    Ok(BenchResult {
        nodes: total_nodes,
        search_ms: total_search_ms,
        setup_ms,
        eval_arch: eval_arch.to_owned(),
        eval_file,
    })
}

fn run_verbose_bench(runs: usize) -> Result<()> {
    const BAR_WIDTH: usize = 15;

    if runs == 0 {
        bail!("vbench count must be greater than zero");
    }

    println!(
        "Sable verbose bench | {runs} runs | depth {BENCH_DEPTH} | {} positions",
        BENCH_POSITIONS.len()
    );

    let started = Instant::now();
    let mut nps_values = Vec::with_capacity(runs);
    draw_bench_progress(0, runs, BAR_WIDTH, 0, 0, 0, None)?;

    for completed in 1..=runs {
        let result = run_bench_once()?;
        let current_nps = result.nps();
        nps_values.push(current_nps);
        let average_nps =
            nps_values.iter().map(|&nps| u128::from(nps)).sum::<u128>() / nps_values.len() as u128;
        let elapsed_secs = started.elapsed().as_secs();
        let eta_secs = elapsed_secs
            .saturating_mul((runs - completed) as u64)
            .checked_div(completed as u64)
            .unwrap_or(0);
        draw_bench_progress(
            completed,
            runs,
            BAR_WIDTH,
            current_nps,
            average_nps as u64,
            elapsed_secs,
            Some(eta_secs),
        )?;
    }

    println!();
    let average_nps =
        nps_values.iter().map(|&nps| u128::from(nps)).sum::<u128>() / nps_values.len() as u128;
    let min_nps = nps_values.iter().copied().min().unwrap_or(0);
    let max_nps = nps_values.iter().copied().max().unwrap_or(0);
    println!(
        "Average: {} nps | Min: {} | Max: {} | Total time: {}",
        format_number(average_nps as u64),
        format_number(min_nps),
        format_number(max_nps),
        format_duration(started.elapsed().as_secs()),
    );
    Ok(())
}

fn draw_bench_progress(
    completed: usize,
    runs: usize,
    bar_width: usize,
    current_nps: u64,
    average_nps: u64,
    elapsed_secs: u64,
    eta_secs: Option<u64>,
) -> Result<()> {
    let filled = completed.saturating_mul(bar_width) / runs;
    let bar = format!("{}{}", "#".repeat(filled), "-".repeat(bar_width - filled));
    let eta = eta_secs
        .map(format_duration)
        .unwrap_or_else(|| "--:--".to_owned());
    print!(
        "\r\x1b[2K[{bar}] {completed:>2}/{runs} | Current: {:>13} nps | Average: {:>13} nps | Elapsed: {} | ETA: {eta}",
        format_number(current_nps),
        format_number(average_nps),
        format_duration(elapsed_secs),
    );
    io::stdout()
        .flush()
        .context("failed to update bench display")
}

fn format_number(value: u64) -> String {
    let digits = value.to_string();
    let mut formatted = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, character) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            formatted.push(',');
        }
        formatted.push(character);
    }
    formatted
}

fn format_duration(seconds: u64) -> String {
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

fn run_bmt5k() -> Result<()> {
    const MOVE_TIME_MS: u64 = 5_000;

    let engine = Engine::default();
    let request = SearchRequest {
        limits: SearchLimits {
            move_time_ms: Some(MOVE_TIME_MS),
            ..Default::default()
        },
        ..Default::default()
    };

    let result = engine.search_with_observer(&request, None, |info| {
        println!("{}", uci::format_uci_info(&engine, info));
    })?;

    match result.best_move {
        Some(best) => {
            if let Some(ponder) = result.ponder_move {
                println!("bestmove {best} ponder {ponder}");
            } else {
                println!("bestmove {best}");
            }
        }
        None => println!("bestmove 0000"),
    }
    Ok(())
}

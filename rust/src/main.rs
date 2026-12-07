//! `splat-mesh` command line entry point.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use splatmesh::{extract_mesh_file, ExtractConfig, VERSION};

struct Args {
    input: PathBuf,
    output: PathBuf,
    config: ExtractConfig,
    json: bool,
    show_progress: bool,
    timing: bool,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("splat-mesh: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;

    let progress = |fraction: f64| {
        eprint!("\r{:3.0}%", (fraction * 100.0).clamp(0.0, 100.0));
    };
    let progress_ref: Option<&(dyn Fn(f64) + Sync)> = if args.show_progress {
        Some(&progress)
    } else {
        None
    };

    let start = Instant::now();
    let result = extract_mesh_file(&args.input, &args.output, &args.config, progress_ref)
        .map_err(|e| e.to_string())?;
    let elapsed = start.elapsed();
    if args.show_progress {
        eprintln!("\r100%");
    }

    if args.json {
        println!("{}", result.report.to_json());
    } else {
        let report = &result.report;
        println!(
            "{} vertices ({} before reduction), {} triangles, {} components, {} boundary, {} non-manifold -> {}",
            report.vertices,
            report.vertices_before_reduction,
            report.triangles,
            report.components,
            report.boundary_edges,
            report.nonmanifold_edges,
            args.output.display()
        );
    }
    if !result.report.vertex_budget_met {
        eprintln!(
            "splat-mesh: vertex target {} not reached ({} kept); no more safe reductions within the pass limits",
            result.report.target_vertices, result.report.vertices,
        );
    }
    if args.timing {
        eprintln!("elapsed: {:.3}s", elapsed.as_secs_f64());
    }
    Ok(())
}

fn parse_args() -> Result<Args, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut config = ExtractConfig::compact();
    let mut json = false;
    let mut show_progress = false;
    let mut timing = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("splat-mesh {VERSION}");
                std::process::exit(0);
            }
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_value(&mut args, "--output")?));
            }
            "--resolution" => config.resolution = parse_value(&mut args, "--resolution")?,
            "--level" => config.level = parse_value(&mut args, "--level")?,
            "--size-normalize" => config.size_normalize = true,
            "--no-size-normalize" => config.size_normalize = false,
            "--min-component-faces" => {
                config.min_component_faces = parse_value(&mut args, "--min-component-faces")?
            }
            "--taubin" => config.taubin_iterations = parse_value(&mut args, "--taubin")?,
            "--target-vertices" => {
                config.target_vertices = parse_value(&mut args, "--target-vertices")?
            }
            "--padding" => config.padding = parse_value(&mut args, "--padding")?,
            "--density-cutoff" => {
                config.density_cutoff = parse_value(&mut args, "--density-cutoff")?
            }
            "--support-sigma" => config.support_sigma = parse_value(&mut args, "--support-sigma")?,
            "--max-radius" => config.max_radius = parse_value(&mut args, "--max-radius")?,
            "--json" => json = true,
            "--progress" => show_progress = true,
            "--timing" => timing = true,
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(format!("unknown option '{other}' (try --help)"));
            }
            positional => {
                if input.is_some() {
                    return Err(format!("unexpected argument '{positional}'"));
                }
                input = Some(PathBuf::from(positional));
            }
        }
    }

    let input = input.ok_or_else(|| "missing input .npz (try --help)".to_string())?;
    let output = output.ok_or_else(|| "missing required --output/-o <mesh.ply>".to_string())?;
    Ok(Args {
        input,
        output,
        config,
        json,
        show_progress,
        timing,
    })
}

fn next_value(args: &mut impl Iterator<Item = String>, name: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {name}"))
}

fn parse_value<T: std::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
    name: &str,
) -> Result<T, String> {
    let raw = next_value(args, name)?;
    raw.parse::<T>()
        .map_err(|_| format!("invalid value '{raw}' for {name}"))
}

fn print_help() {
    println!(
        "splat-mesh {VERSION}
Convert Gaussian splats (.npz or Remi .splat) to a triangle mesh (.ply) on the CPU.

USAGE:
    splat-mesh <input.npz|input.splat> -o <output.ply> [OPTIONS]

The input type is detected from the file contents:
  .npz    numeric arrays (positions, scales, rotations, opacities, sh_dc)
  .splat  native Remi REMIGAUS container (14 float32 per splat)

OPTIONS:
    -o, --output <PATH>            Output .ply (required)
        --resolution <N>           Voxel grid resolution per axis [256]
        --level <F>                Iso-level in (0, 1) [0.05]
        --size-normalize           Normalise splat sizes (default on)
        --no-size-normalize        Disable size normalisation
        --min-component-faces <N>  Drop components below N faces [500]
        --target-vertices <N>      Best-effort output vertex budget; 0 disables [150000]
        --taubin <N>               Taubin smoothing iterations after reduction [2]
        --padding <F>              Bounds padding fraction [0.05]
        --density-cutoff <F>       Per-voxel contribution cutoff [0.0001]
        --support-sigma <F>        Support radius in sigma [3.0]
        --max-radius <N>           Max support radius in voxels [16]
        --json                     Print the report as JSON
        --progress                 Print progress to stderr
        --timing                   Print elapsed time to stderr
    -h, --help                     Print this help
    -V, --version                  Print version"
    );
}

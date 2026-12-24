//! Benchmark Pecania and Crater on shared inputs and measure how much work searches do.
mod boolean;
mod connect;
mod distance;
mod fields;
mod gpu;
mod inside;
mod meshes;
mod search;
mod simulate;
mod surface;

use std::time::{Duration, Instant};

const USAGE: &str = "\
crater_reference <command>
  count <mesh>                    nodes read per search, for three triangle orders
  simulate <mesh>                 the same on the CPU, for several kinds of tree
  search <mesh> <rounds>          time nearest points and rays
  prepare <mesh> <rounds>         time building the search tree
  weld <mesh> <rounds>            time welding the mesh's separate triangles
  clean <mesh> <rounds>           time welding, then removing bad and repeated faces
  links <mesh> <rounds>           time finding shared edges and loose pieces
  orient <mesh> <rounds>          time making neighbors face the same way
  fields <mesh> <rounds>          time vertex normals, smoothing and curvature
  distance <mesh> <rounds>        time picking random points and measuring to another mesh
  inside <mesh> <rounds>          time finding which points lie inside a mesh
  simplify <mesh> <jobs> <rounds> time reducing copies to a quarter
  boolean <corpus> <rounds>       time bunny minus teapot
  batch <corpus> <jobs> <rounds>  time many Booleans at once
  batches <corpus> <jobs> <rounds> time them in groups of different sizes
  occupancy <corpus> <rounds>     time copies of one Boolean, to see how many fit
A mesh is a triangle count for a generated torus, or the path of an OFF file.
Write uneven100000 for a torus that is bumpy on one side only.
A corpus is the folder that holds bunny.off and teapot.off.";

/// A benchmark name and a function that takes the round number, including warmups.
pub type Task<'a> = (&'static str, Box<dyn FnMut(usize) + 'a>);

/// Run each task once per round. Exclude warmups and print the median,
/// minimum and 90th percentile in milliseconds.
pub fn race(title: &str, warmups: usize, rounds: usize, mut tasks: Vec<Task>) {
    assert!(rounds > 0, "at least one round is needed");
    let n = tasks.len();
    let mut times = vec![vec![]; n];
    for round in 0..warmups + rounds {
        for step in 0..n {
            // Let each task go first in turn, then repeat in reverse order.
            let turn = (round + step) % n;
            let forward = (round / n).is_multiple_of(2);
            let i = if forward { turn } else { n - 1 - turn };
            let start = Instant::now();
            tasks[i].1(round);
            if round >= warmups {
                times[i].push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    println!("## {title} ({rounds} rounds)");
    for ((name, _), times) in tasks.iter().zip(&mut times) {
        times.sort_by(f64::total_cmp);
        let at = |part: f64| times[((times.len() - 1) as f64 * part).round() as usize];
        let (median, least, slow) = (at(0.5), times[0], at(0.9));
        println!("{name:<42} median {median:>9.3} ms  min {least:>9.3}  p90 {slow:>9.3}");
    }
}

/// Stop the benchmark after `TIME_LIMIT` seconds (60 by default).
fn limit_time() {
    let seconds = std::env::var("TIME_LIMIT").map_or(60, |s| s.parse().expect("TIME_LIMIT"));
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(seconds));
        eprintln!("stopped after {seconds} s; set TIME_LIMIT to allow longer runs");
        std::process::exit(2);
    });
}

fn main() {
    limit_time();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let number = |s: &str| {
        s.parse::<usize>()
            .unwrap_or_else(|_| panic!("not a number: {s}"))
    };
    match args[..] {
        ["count", mesh] => search::count(mesh),
        ["simulate", mesh] => simulate::run(mesh),
        ["search", mesh, rounds] => search::time(mesh, number(rounds)),
        ["prepare", mesh, rounds] => search::prepare(mesh, number(rounds)),
        ["weld", mesh, rounds] => surface::weld(mesh, number(rounds)),
        ["clean", mesh, rounds] => connect::clean(mesh, number(rounds)),
        ["links", mesh, rounds] => connect::links(mesh, number(rounds)),
        ["orient", mesh, rounds] => connect::orient(mesh, number(rounds)),
        ["fields", mesh, rounds] => fields::time(mesh, number(rounds)),
        ["distance", mesh, rounds] => distance::time(mesh, number(rounds)),
        ["inside", mesh, rounds] => inside::time(mesh, number(rounds)),
        ["simplify", mesh, jobs, rounds] => surface::simplify(mesh, number(jobs), number(rounds)),
        ["boolean", corpus, rounds] => boolean::single(corpus, number(rounds)),
        ["batch", corpus, jobs, rounds] => boolean::batch(corpus, number(jobs), number(rounds)),
        ["batches", corpus, jobs, rounds] => boolean::batches(corpus, number(jobs), number(rounds)),
        ["occupancy", corpus, rounds] => boolean::occupancy(corpus, number(rounds)),
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(1);
        }
    }
}

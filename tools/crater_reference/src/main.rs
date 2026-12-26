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
A corpus is the folder that holds bunny.off and teapot.off.
Set BACK_TO_BACK=1 to repeat each library without a break instead of taking turns.";

/// A benchmark name and a function that takes the round number, including warmups.
pub type Task<'a> = (&'static str, Box<dyn FnMut(usize) + 'a>);

/// Returns true when `BACK_TO_BACK` is set to `1` to group runs of each task.
pub fn back_to_back() -> bool {
    std::env::var("BACK_TO_BACK").is_ok_and(|value| value == "1")
}

/// Returns the task index and round number for each run, including warmups.
/// By default, each task runs once per round.
///
/// In back-to-back mode, each task runs half its measured rounds together,
/// rounded up. Tasks finish their remaining rounds in reverse task order.
/// Each task warms up before both groups.
fn schedule(
    tasks: usize,
    warmups: usize,
    rounds: usize,
    back_to_back: bool,
) -> Vec<(usize, usize)> {
    if back_to_back {
        let middle = warmups + rounds.div_ceil(2);
        let block = |task, from, to| (0..warmups).chain(from..to).map(move |r| (task, r));
        let first = (0..tasks).flat_map(|task| block(task, warmups, middle));
        let second = (0..tasks).rev();
        let second = second.flat_map(|task| block(task, middle, warmups + rounds));
        return first.chain(second).collect();
    }
    let turns = |round: usize| {
        (0..tasks).map(move |step| {
            // Rotate the starting task each round. Reverse direction after a full cycle.
            let turn = (round + step) % tasks;
            let forward = (round / tasks).is_multiple_of(2);
            (if forward { turn } else { tasks - 1 - turn }, round)
        })
    };
    (0..warmups + rounds).flat_map(turns).collect()
}

/// Prints each task’s median, minimum and 90th percentile time in milliseconds.
/// Warmup runs do not count toward these results. Tasks take turns each round
/// unless `BACK_TO_BACK=1` groups consecutive runs of each task.
///
/// Panics if `rounds` is zero.
pub fn race(title: &str, warmups: usize, rounds: usize, mut tasks: Vec<Task>) {
    assert!(rounds > 0, "at least one round is needed");
    let mut times = vec![vec![]; tasks.len()];
    for (task, round) in schedule(tasks.len(), warmups, rounds, back_to_back()) {
        let start = Instant::now();
        tasks[task].1(round);
        if round >= warmups {
            times[task].push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    let mode = if back_to_back() {
        "back to back"
    } else {
        "in turn"
    };
    println!("## {title} ({rounds} rounds, {mode})");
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

#[cfg(test)]
mod tests {
    use super::schedule;

    #[test]
    fn back_to_back_runs_each_task_in_two_mirrored_blocks() {
        let runs = schedule(2, 1, 3, true);
        let first = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)];
        let second = [(1, 0), (1, 3), (0, 0), (0, 3)];
        assert_eq!(runs, [&first[..], &second[..]].concat());
    }

    #[test]
    fn in_turn_alternates_within_each_round() {
        let runs = schedule(2, 1, 3, false);
        let expected = [
            [(0, 0), (1, 0)],
            [(1, 1), (0, 1)],
            [(1, 2), (0, 2)],
            [(0, 3), (1, 3)],
        ];
        assert_eq!(runs, expected.concat());
    }
}

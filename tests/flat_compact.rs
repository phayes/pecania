//! Check arbitrary simultaneous deletions against permuted ID tables.
#[path = "support/classify.rs"]
mod classify;
#[path = "support/device.rs"]
mod device;
use mopmesh::workgroup::INVALID;
use workgroup::config::WorkgroupConfig;

struct Trials {
    cap: usize,
    cases: Vec<u32>,
    expected: Vec<u32>,
    seed: u32,
}

impl Trials {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            cases: vec![],
            expected: vec![],
            seed: 123,
        }
    }

    fn roll(&mut self) -> usize {
        self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.seed >> 8) as usize
    }

    fn add(&mut self, erased: &[bool], fault: u32) {
        let n = erased.len();
        let cap = self.cap;
        assert!(n <= cap);
        let mut ids: Vec<_> = (0..cap).collect();
        for i in (2..=cap).rev() {
            ids.swap(i - 1, self.roll() % i);
        }
        let mut generations: Vec<_> = (0..cap).map(|i| 13 + i as u32).collect();
        if n != 0 {
            generations[ids[0]] = INVALID - 1;
        }
        let table = |ids: &[usize], generations: &[u32]| {
            let mut t = vec![[0u32; 3]; cap];
            for (i, &id) in ids.iter().enumerate() {
                t[i][0] = id as u32;
                t[id][1] = i as u32;
                t[id][2] = generations[id];
            }
            t
        };
        let mut original = table(&ids, &generations);
        match fault {
            0 => (),
            1 => assert_ne!(n, 0),                   // short binding
            2 => original[ids[n - 1]][1] = n as u32, // bad inverse
            3 => original[ids[n - 1]][2] = INVALID,  // exhausted live ID
            4 => original[n - 1][0] = INVALID,       // corrupt row
            _ => unreachable!(),
        }
        self.cases.extend([n as u32, cap as u32, fault, INVALID]);
        self.cases.extend_from_slice(original.as_flattened());
        self.cases
            .extend((0..cap).map(|i| u32::from(i < n && erased[i])));

        let mut out = vec![INVALID; 7 + 5 * cap];
        let after = erased.iter().filter(|&&d| !d).count();
        out[..4].copy_from_slice(&[1, 1, u32::from(fault == 0), after as u32]);
        if fault == 1 {
            out[..4].fill(0);
        } else {
            out[4] = (n - after) as u32;
            let mut sources: Vec<_> = (after..n).filter(|&i| !erased[i]).rev().collect();
            for (i, &dead) in erased.iter().enumerate() {
                if dead {
                    generations[ids[i]] = generations[ids[i]].saturating_add(1);
                }
            }
            for i in 0..after {
                let source = if erased[i] { sources.pop().unwrap() } else { i };
                ids.swap(i, source);
                out[5 + source] = i as u32;
                out[5 + n + i] = source as u32;
            }
            assert!(sources.is_empty());
        }
        let final_table = if fault == 0 {
            table(&ids, &generations)
        } else {
            original
        };
        out[6 + 2 * cap..][..3 * cap].copy_from_slice(final_table.as_flattened());
        self.expected.extend(out);
    }

    fn run(&self, lanes: u32, scratch: u32) {
        let stride = 7 + 5 * self.cap;
        let count = self.expected.len() / stride;
        let results = classify::run_configured::<1>(
            "flat_compact",
            &self.cases,
            self.expected.len(),
            count as u32,
            false,
            Some(WorkgroupConfig::linear(lanes).with_scratch_words(scratch)),
        );
        for (i, (result, want)) in results
            .as_flattened()
            .chunks_exact(stride)
            .zip(self.expected.chunks_exact(stride))
            .enumerate()
        {
            let info = &self.cases[i * (4 + 4 * self.cap)..];
            if scratch >= lanes {
                for (j, (&x, &y)) in result.iter().zip(want).enumerate() {
                    assert_eq!(
                        x, y,
                        "{lanes} lanes, case {i}, n = {}, fault {}, word {j}",
                        info[0], info[2]
                    );
                }
            } else {
                assert_eq!(&result[..4], &[u32::from(info[2] != 1), 0, 0, 0]);
                assert_eq!(
                    &result[6 + 2 * self.cap..][..3 * self.cap],
                    &info[4..][..3 * self.cap]
                );
            }
        }
        println!("{count} plans at {lanes} lanes with {scratch} scratch words");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn compact_holes_and_handle_transpositions_are_lane_independent() {
    let mut small = Trials::new(13);
    for n in 0..=11 {
        for mask in 0..(1u32 << n) {
            small.add(&(0..n).map(|i| mask & (1 << i) != 0).collect::<Vec<_>>(), 0);
        }
    }
    let mut large = Trials::new(1025);
    for n in [
        1, 2, 3, 63, 64, 65, 127, 128, 129, 255, 256, 257, 769, 1024, 1025,
    ] {
        let half: Vec<_> = (0..n).map(|i| i < n / 2).collect();
        large.add(&half, 0);
        large.add(&(0..n).map(|i| i >= n / 2).collect::<Vec<_>>(), 0);
        large.add(&vec![true; n], 0);
        large.add(&vec![false; n], 0);
        for fault in 1..=4 {
            large.add(&half, fault);
        }
        for threshold in [1, 32, 128, 250, 255] {
            let dead: Vec<_> = (0..n).map(|_| large.roll() % 256 < threshold).collect();
            large.add(&dead, 0);
        }
    }
    for lanes in [1, 3, 64, 128, 256] {
        small.run(lanes, lanes);
        large.run(lanes, lanes);
    }
    large.run(64, 63);
}

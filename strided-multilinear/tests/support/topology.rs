//! API-neutral inputs of the strided-rs#544 topology tests.
//!
//! The same file is compiled by the pre-change generator (which wrote
//! `tests/fixtures/topology_544.txt` from the plan that bakes a topology into
//! `compile`) and by the test that replays those graphs through **one** plan. It
//! holds only data: graphs, fixed-seed values, the descriptor as plain tuples and
//! the hash, so both sides feed identical bits to different APIs.

/// One directed graph: `senders[e] -> receivers[e]`, edges in arbitrary order.
pub struct Graph {
    pub nodes: usize,
    pub senders: Vec<i32>,
    pub receivers: Vec<i32>,
}

/// Fixed-seed generator (SplitMix64), so every run sees the same bits.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    /// A value in `(-1, 1)` scaled by a power of two in `2^-6 ..= 2^5`, so partial
    /// sums of different magnitudes make the summation order visible in the bits.
    pub fn value(&mut self) -> f64 {
        let word = self.next();
        let mantissa = (word >> 11) as f64 / (1u64 << 53) as f64;
        let scale = f64::from(1u32 << (word & 7)) / 64.0 * 4.0;
        (mantissa - 0.5) * 2.0 * scale
    }
}

pub fn values(rng: &mut Rng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.value()).collect()
}

/// The graphs of the suite. `hub` has runs longer than one 256-row block on both
/// sides, an empty run, and a batch of several blocks, so the multi-block paths
/// run; the others are small and permuted.
pub fn graphs() -> Vec<(&'static str, Graph)> {
    let mut out = Vec::new();
    // Tiny: grouped receivers (identity permutation) next to scattered senders.
    out.push((
        "tiny",
        Graph {
            nodes: 3,
            senders: vec![0, 1, 2, 0, 1, 2],
            receivers: vec![0, 0, 1, 1, 2, 2],
        },
    ));
    let mut rng = Rng::new(7);
    for (name, nodes, edges) in [
        ("small", 5usize, 12usize),
        ("medium", 9, 61),
        ("wide", 33, 200),
    ] {
        let senders = (0..edges).map(|_| rng.below(nodes) as i32).collect();
        let receivers = (0..edges).map(|_| rng.below(nodes) as i32).collect();
        out.push((
            name,
            Graph {
                nodes,
                senders,
                receivers,
            },
        ));
    }
    // Hub: node 0 receives 300 edges and sends 280, node 1 receives 50, node 2
    // receives none, the rest are spread out. 700 edges: three shared blocks.
    let nodes = 6usize;
    let mut senders = Vec::new();
    let mut receivers = Vec::new();
    for edge in 0..700usize {
        let receiver = if edge < 300 {
            0
        } else if edge < 350 {
            1
        } else {
            3 + rng.below(3)
        };
        let sender = if edge % 5 < 2 { 0 } else { rng.below(nodes) };
        senders.push(sender as i32);
        receivers.push(receiver as i32);
    }
    // Interleave so the permutation is non-trivial.
    for index in (1..senders.len()).rev() {
        let other = rng.below(index + 1);
        senders.swap(index, other);
        receivers.swap(index, other);
    }
    out.push((
        "hub",
        Graph {
            nodes,
            senders,
            receivers,
        },
    ));
    // A graph with no edges, and a single isolated pair: empty runs only.
    out.push((
        "empty",
        Graph {
            nodes: 4,
            senders: vec![],
            receivers: vec![],
        },
    ));
    out
}

/// Segments and lanes of the suite's buffers.
pub const SEG: usize = 2;
pub const LANES: usize = 4;
pub const Y_SEG: usize = 3;

/// One operation: operand buffer ids (last is the output) and its paths as
/// `(segment ids, coefficient)`.
pub type OpDesc = (Vec<u32>, Vec<(Vec<u32>, f64)>);

/// The descriptor: buffers `0 x`, `1 y`, `2 w`, `3 g` (inputs), `4 out_r`,
/// `5 out_s`, `6 shared`, `7 per_edge` (outputs).
pub fn operations() -> Vec<OpDesc> {
    vec![
        (
            vec![0, 1, 2, 4],
            vec![
                (vec![0, 0, 0, 0], 0.5),
                (vec![1, 1, 1, 0], -0.25),
                (vec![0, 2, 1, 1], 1.5),
                (vec![1, 0, 0, 1], 0.75),
                (vec![1, 2, 0, 1], -1.25),
                (vec![0, 1, 1, 0], 2.0),
            ],
        ),
        (
            vec![3, 1, 2, 5],
            vec![
                (vec![0, 0, 0, 0], 1.0),
                (vec![1, 1, 1, 1], 0.5),
                (vec![0, 2, 1, 0], -0.5),
                (vec![1, 0, 0, 1], 1.25),
            ],
        ),
        (
            vec![0, 1, 3, 6],
            vec![
                (vec![0, 0, 0, 0], 1.0),
                (vec![1, 1, 1, 1], -1.0),
                (vec![0, 2, 1, 0], 0.5),
                (vec![1, 2, 0, 1], 0.25),
            ],
        ),
        (
            vec![0, 3, 7],
            vec![
                (vec![0, 0, 0], 0.5),
                (vec![1, 1, 1], 1.5),
                (vec![0, 1, 0], 2.0),
            ],
        ),
    ]
}

/// FNV-1a over the bit patterns, one word per element.
pub fn fnv(bits: impl Iterator<Item = u64>) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for word in bits {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    hash
}

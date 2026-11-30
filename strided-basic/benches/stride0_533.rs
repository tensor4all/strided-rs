//! Stride-0 (broadcast) operands in the one- and three-operand inner loops
//! (tensor4all/strided-rs#533), with the non-broadcast rows that must not regress.
//!
//! `harness = false`: a table. Every row is `Exec::serial()`, 16,384 f32; the number is
//! the median over [`REPS`] samples of microseconds per call.
//!
//! ```text
//! taskset -c 4 cargo bench -p strided-basic --bench stride0_533
//! ```
//!
//! The source uses only the public API, so the same file measures any revision.

use std::hint::black_box;
use std::time::Instant;

use strided_basic::{map_into, zip_map2_into, zip_map3_into, Exec, StridedView, StridedViewMut};

const N: usize = 16384;
const REPS: usize = 31;
/// Calls per sample.
const CALLS: usize = 2000;

fn median_us(mut body: impl FnMut()) -> f64 {
    for _ in 0..200 {
        body();
    }
    let mut s: Vec<f64> = (0..REPS)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..CALLS {
                body();
            }
            t.elapsed().as_secs_f64() * 1e6 / CALLS as f64
        })
        .collect();
    s.sort_by(f64::total_cmp);
    s[REPS / 2]
}

fn main() {
    let big: Vec<f32> = (0..2 * N).map(|i| (i % 31) as f32 - 15.0).collect();
    let big2: Vec<f32> = (0..N).map(|i| (i % 17) as f32).collect();
    let big3: Vec<f32> = (0..N).map(|i| (i % 13) as f32).collect();
    let one = [1.5f32];
    let mut out = vec![0.0f32; N];
    println!("serial, {N} f32, median of {REPS} samples x {CALLS} calls, us/call");

    macro_rules! v {
        ($d:expr, $s:expr) => {
            StridedView::<f32>::new(&$d, &[N], &[$s], 0).unwrap()
        };
    }
    macro_rules! row {
        ($name:expr, $body:expr) => {{
            let t = median_us($body);
            println!("{:<44} {:>8.2}", $name, t);
        }};
    }

    row!("map_into  src stride 0 (broadcast)", || {
        let a = v!(one, 0);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        map_into(&mut d, &a, |x| x * 2.0, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("map_into  src stride 1 (compact)", || {
        let a = v!(big, 1);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        map_into(&mut d, &a, |x| x * 2.0, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("map_into  src stride 2 (generic path)", || {
        let a = v!(big, 2);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        map_into(&mut d, &a, |x| x * 2.0, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("zip_map2 both stride 0 (existing fast path)", || {
        let a = v!(one, 0);
        let b = v!(one, 0);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        zip_map2_into(&mut d, &a, &b, |x, y| x + y, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("zip_map3 all compact", || {
        let a = v!(big, 1);
        let b = v!(big2, 1);
        let c = v!(big3, 1);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        zip_map3_into(&mut d, &a, &b, &c, |x, y, z| x * y + z, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("zip_map3 a stride 0", || {
        let a = v!(one, 0);
        let b = v!(big2, 1);
        let c = v!(big3, 1);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        zip_map3_into(&mut d, &a, &b, &c, |x, y, z| x * y + z, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("zip_map3 c stride 0", || {
        let a = v!(big, 1);
        let b = v!(big2, 1);
        let c = v!(one, 0);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        zip_map3_into(&mut d, &a, &b, &c, |x, y, z| x * y + z, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("zip_map3 b,c stride 0", || {
        let a = v!(big, 1);
        let b = v!(one, 0);
        let c = v!(one, 0);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        zip_map3_into(&mut d, &a, &b, &c, |x, y, z| x * y + z, Exec::serial()).unwrap();
        black_box(&out);
    });
    row!("zip_map3 a stride 2 (generic path)", || {
        let a = v!(big, 2);
        let b = v!(big2, 1);
        let c = v!(big3, 1);
        let mut d = StridedViewMut::new(&mut out, &[N], &[1], 0).unwrap();
        zip_map3_into(&mut d, &a, &b, &c, |x, y, z| x * y + z, Exec::serial()).unwrap();
        black_box(&out);
    });
}

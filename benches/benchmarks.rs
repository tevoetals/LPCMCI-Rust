//! Benchmarks for LPCMCI performance testing

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use ndarray::Array2;
use rand::Rng;

use lpcmci::{LPCMCI, LPCMCIConfig, GpuBackend};
use lpcmci::cond_ind_test::{ParCorr, BatchParCorr, CondIndTest};
use lpcmci::types::{Node, TimeSeriesData};

fn generate_test_data(t: usize, n: usize) -> Array2<f64> {
    let mut rng = rand::thread_rng();
    let mut data = Array2::zeros((t, n));
    
    for i in 0..t {
        for j in 0..n {
            data[[i, j]] = rng.gen::<f64>();
        }
    }
    
    // Add some causal structure
    for i in 1..t {
        for j in 1..n {
            data[[i, j]] += 0.5 * data[[i-1, j-1]];
        }
    }
    
    data
}

fn bench_parcorr(c: &mut Criterion) {
    let mut group = c.benchmark_group("ParCorr");
    
    for size in [100, 500, 1000, 5000].iter() {
        let data = generate_test_data(*size, 10);
        let ts_data = TimeSeriesData::new(data);
        let parcorr = ParCorr::new("analytic");
        
        group.bench_with_input(
            BenchmarkId::new("single_test", size),
            size,
            |b, _| {
                b.iter(|| {
                    parcorr.run_test(
                        &[Node::new(0, 0)],
                        &[Node::new(1, -1)],
                        &[Node::new(2, 0)],
                        &ts_data,
                        2,
                        0.05,
                    )
                })
            },
        );
    }
    
    group.finish();
}

fn bench_batch_parcorr(c: &mut Criterion) {
    let mut group = c.benchmark_group("BatchParCorr");
    
    for size in [500, 1000, 5000].iter() {
        let data = generate_test_data(*size, 10);
        let ts_data = TimeSeriesData::new(data);
        let batch = BatchParCorr::new(&ts_data, 2, "analytic");
        
        // Generate test pairs
        let tests: Vec<(Node, Node, Vec<Node>)> = (0..100)
            .map(|i| {
                (
                    Node::new(i % 10, -(i as i32 % 2)),
                    Node::new((i + 1) % 10, 0),
                    vec![Node::new((i + 2) % 10, 0)],
                )
            })
            .collect();
        
        group.bench_with_input(
            BenchmarkId::new("batch_100_tests", size),
            size,
            |b, _| {
                b.iter(|| {
                    batch.run_tests_batch(black_box(&tests), 0.05)
                })
            },
        );
    }
    
    group.finish();
}

fn bench_lpcmci_full(c: &mut Criterion) {
    let mut group = c.benchmark_group("LPCMCI_Full");
    group.sample_size(10);  // Fewer samples for expensive benchmarks
    
    for (t, n) in [(500, 5), (1000, 5), (1000, 10)].iter() {
        let data = generate_test_data(*t, *n);
        
        group.bench_with_input(
            BenchmarkId::new("full_run", format!("{}x{}", t, n)),
            &(*t, *n),
            |b, _| {
                b.iter(|| {
                    let mut lpcmci = LPCMCI::new(
                        data.clone(),
                        "analytic",
                        GpuBackend::None,
                    );
                    
                    lpcmci.run(
                        LPCMCIConfig {
                            tau_max: 2,
                            pc_alpha: 0.05,
                            verbosity: 0,
                            ..Default::default()
                        },
                        None,
                    )
                })
            },
        );
    }
    
    group.finish();
}

fn bench_gpu_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("GPU_Comparison");
    group.sample_size(10);
    
    let data = generate_test_data(2000, 10);
    
    // CPU
    group.bench_function("cpu", |b| {
        b.iter(|| {
            let mut lpcmci = LPCMCI::new(
                data.clone(),
                "analytic",
                GpuBackend::None,
            );
            
            lpcmci.run(
                LPCMCIConfig {
                    tau_max: 2,
                    pc_alpha: 0.05,
                    verbosity: 0,
                    ..Default::default()
                },
                None,
            )
        })
    });
    
    // Auto (uses best available)
    group.bench_function("auto_gpu", |b| {
        b.iter(|| {
            let mut lpcmci = LPCMCI::new(
                data.clone(),
                "analytic",
                GpuBackend::Auto,
            );
            
            lpcmci.run(
                LPCMCIConfig {
                    tau_max: 2,
                    pc_alpha: 0.05,
                    verbosity: 0,
                    ..Default::default()
                },
                None,
            )
        })
    });
    
    group.finish();
}

criterion_group!(
    benches,
    bench_parcorr,
    bench_batch_parcorr,
    bench_lpcmci_full,
    bench_gpu_comparison,
);

criterion_main!(benches);

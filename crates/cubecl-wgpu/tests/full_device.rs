//! An allocation the device has no memory for reaches the caller as an error, and no wrong number.
//!
//! wgpu hands out an invalid buffer then, and tells only the device's uncaptured-error handler,
//! which on a registered device is its owner's. The device drops all work on such a buffer, so
//! whoever takes the result would get whatever its memory held.
//!
//! One device here may use a small part of the card's memory. The driver counts what this process
//! uses, so other programs keep theirs. But it also refuses the buffers that wgpu needs for a
//! write then, which a full card does not, and wgpu gives the device up. So the other devices have
//! a limit of the runtime.
//!
//! SPIR-V kernels need a device that `CubeCL` requested, which takes no budget, and their
//! allocations do not go through wgpu.
#![cfg(not(any(target_family = "wasm", target_os = "macos", feature = "spirv")))]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cubecl_core as cubecl;
use cubecl_core::{
    ir::{ElemType, FloatKind},
    prelude::*,
};
use cubecl_environment::future::block_on;
use cubecl_server::{
    client::Client,
    runtime::Runtime,
    server::{Handle, ServerError},
    throughput::{ThroughputBenchmarker, ThroughputError, ThroughputKey, ThroughputMode},
};
use cubecl_std::throughput::{LaunchConfig, compute_direct, launch_overhead};
use cubecl_wgpu::{
    AutoCompiler, RuntimeOptions, WgpuRuntime, WgpuServer, WgpuSetup, init_device, wgpu,
};

/// Percent of the card's memory that a device may use.
const SMALL: u8 = 2;
const BLOCK: usize = 16 << 20;
/// A result of a run.
const RESULT: usize = 4 << 20;
const WORDS: usize = RESULT / size_of::<u32>();
/// The most memory of a device with a limit.
const LIMIT: u64 = 64 << 20;

#[cube(launch)]
fn add(input: &[u32], out: &mut [u32], amount: u32) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] + amount;
    }
}

#[cube(launch)]
fn add_twice(input: &[u32], first: &mut [u32], second: &mut [u32], amount: u32) {
    if ABSOLUTE_POS < first.len() {
        first[ABSOLUTE_POS] = input[ABSOLUTE_POS] + amount;
        second[ABSOLUTE_POS] = input[ABSOLUTE_POS] + amount;
    }
}

/// The tests are one process to the driver, so only one of them uses the memory at a time.
static MEMORY: Mutex<()> = Mutex::new(());

/// A registered device with little memory.
struct SmallDevice {
    client: Client,
    /// What the handler of its owner heard.
    errors: Arc<Mutex<Vec<String>>>,
    _alone: MutexGuard<'static, ()>,
}

impl SmallDevice {
    /// The driver keeps the budget. `None` without a Vulkan adapter.
    fn with_budget() -> Option<Self> {
        Self::new(Some(SMALL), None)
    }

    /// The runtime keeps the limit. `None` without a Vulkan adapter.
    fn with_limit() -> Option<Self> {
        Self::new(None, Some(LIMIT))
    }

    fn new(budget: Option<u8>, max_memory: Option<u64>) -> Option<Self> {
        let alone = MEMORY.lock().unwrap_or_else(PoisonError::into_inner);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
                for_resource_creation: budget,
                for_device_loss: None,
            },
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        };
        let adapter = block_on(instance.request_adapter(&options)).ok()?;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            required_limits: adapter.limits(),
            // Small blocks, so that the device reserves little beyond what it is asked for.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .ok()?;
        let errors = Arc::new(Mutex::new(Vec::new()));
        let heard = errors.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            heard.lock().unwrap().push(error.to_string());
        }));
        let setup = WgpuSetup {
            instance,
            backend: adapter.get_info().backend,
            adapter,
            device: device.clone(),
            queue,
        };
        let options = RuntimeOptions {
            max_memory,
            ..RuntimeOptions::default()
        };
        let registered = init_device(setup, options);
        Some(Self {
            client: <WgpuRuntime>::client(&registered),
            errors,
            _alone: alone,
        })
    }

    /// Take the rest of its limit, so that there is no page left for the arguments of a launch.
    fn fill(&self) -> Vec<Handle> {
        let take = |()| {
            let mut taken = Vec::new();
            for size in [1 << 20, 1 << 10, 32] {
                loop {
                    let buffer = self.client.empty(size);
                    if self.client.check([&buffer]).is_err() {
                        break;
                    }
                    taken.push(buffer);
                }
            }
            taken
        };
        self.client.memory_dedicated_allocation((), take)
    }

    /// The buffer, by every way it can leave: a read, one that is awaited, the bare resource, and
    /// a check, after which the caller uses what it wrote itself.
    fn take(&self, handle: &Handle) -> [Result<Vec<u32>, ServerError>; 4] {
        let words = |bytes: &[u8]| u32::from_bytes(bytes).to_vec();
        let awaited = block_on(self.client.read_async(vec![handle.clone()]));
        let resource = self
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(handle.clone());
        [
            self.client.read_one(handle.clone()).map(|it| words(&it)),
            awaited.map(|all| words(&all[0])),
            resource.map(|_| Vec::new()),
            self.client.check([handle]).map(|()| Vec::new()),
        ]
    }

    fn launch_add(&self, input: &Handle, output: &Handle, amount: u32) {
        let words = input.size() as usize / size_of::<u32>();
        add::launch(
            &self.client,
            CubeCount::Static(words.div_ceil(256 * 64) as u32, 64, 1),
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(input.clone(), words) },
            unsafe { BufferArg::from_raw_parts(output.clone(), words) },
            amount,
        );
    }

    /// Many launches after each other, as in a run of a model, with results of `RESULT` bytes that
    /// are all kept. Reads nothing.
    fn run(&self, input: &Handle) -> Vec<Handle> {
        let launch = |step| {
            let output = self.client.empty(RESULT);
            self.launch_add(input, &output, step);
            output
        };
        (0..100).map(launch).collect()
    }

    /// How many results of a run with an `input` of ones are right. The others have to fail.
    fn fitted(&self, results: &[Handle]) -> usize {
        let is_right = |(step, result): (u32, &Handle)| match self.client.read_one(result.clone()) {
            Ok(bytes) => {
                assert!(u32::from_bytes(&bytes).iter().all(|&it| it == step + 1));
                true
            }
            Err(err) => {
                assert!(err.to_string().contains("out of device memory"), "{err}");
                assert!(!err.is_device_poisoned(), "{err}");
                false
            }
        };
        (0..).zip(results).filter(|&it| is_right(it)).count()
    }

    /// Compute with two buffers of `bytes`.
    fn compute(&self, bytes: usize) {
        let input = self.filled(bytes / 4, 7);
        let output = self.client.empty(bytes);
        self.launch_add(&input, &output, 1);
        let [read, awaited, ..] = self.take(&output);
        assert_eq!(read.unwrap(), vec![8; bytes / 4]);
        assert_eq!(awaited.unwrap(), vec![8; bytes / 4]);
    }

    fn plus_one(&self, input: &Handle) -> Handle {
        let output = self.client.empty(RESULT);
        self.launch_add(input, &output, 1);
        output
    }

    fn filled(&self, words: usize, value: u32) -> Handle {
        self.client
            .create_from_slice(u32::as_bytes(&vec![value; words]))
    }
}

macro_rules! small_device {
    ($kind:ident) => {
        match SmallDevice::$kind() {
            Some(small) => small,
            None => return eprintln!("skipped, because there is no Vulkan adapter"),
        }
    };
}

/// wgpu hands out an invalid buffer then. Nothing is written here, because wgpu needs memory for a
/// write as well, see above.
#[test]
fn a_buffer_that_the_driver_refuses_carries_the_failure() {
    let small = small_device!(with_budget);
    // 2 GiB, of which the device gets a few hundred MiB.
    let mut kept = Vec::new();
    let refused = (0..128).find_map(|_| {
        let buffer = small.client.empty(BLOCK);
        let refused = small.client.check([&buffer]).err();
        kept.push(buffer);
        refused
    });
    let Some(err) = refused else {
        return eprintln!("skipped, because this driver has no memory budget");
    };
    assert!(err.to_string().contains("out of device memory"), "{err}");
    assert!(!err.is_device_poisoned(), "{err}");
    // The owner of the device hears nothing of it, since the buffer says it.
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

#[test]
fn only_what_depends_on_a_failed_allocation_fails() {
    let small = small_device!(with_limit);
    let mut kept = vec![small.filled(WORDS, 0)];
    for step in 0..32 {
        kept.push(small.plus_one(&kept[step]));
    }
    let failed = kept.iter().position(|it| small.client.check([it]).is_err());
    let failed = failed.expect("this is twice the limit");
    for result in &kept[failed..] {
        for way_out in small.take(result) {
            let err = way_out.expect_err("this was never computed");
            assert!(err.to_string().contains("out of device memory"), "{err}");
            assert!(!err.is_device_poisoned(), "{err}");
        }
    }

    // What the device computed before is still right.
    let [read, awaited, resource, checked] = small.take(&kept[failed - 1]);
    assert_eq!(read.unwrap(), vec![failed as u32 - 1; WORDS]);
    assert_eq!(awaited.unwrap(), vec![failed as u32 - 1; WORDS]);
    assert!(resource.is_ok());
    assert!(checked.is_ok());

    // With its memory back, the device goes on.
    kept.truncate(1);
    let [again, ..] = small.take(&small.plus_one(&kept[0]));
    assert_eq!(again.unwrap(), vec![1; WORDS]);
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

/// A fused kernel has many outputs, and one without memory fails them all.
#[test]
fn every_output_of_a_failed_launch_says_why() {
    let small = small_device!(with_limit);
    let input = small.filled(1024, 1);
    let first = small.client.empty(1024 * size_of::<u32>());
    let second = small.client.empty(2 * LIMIT as usize);
    add_twice::launch(
        &small.client,
        CubeCount::Static(4, 1, 1),
        CubeDim::new_1d(256),
        unsafe { BufferArg::from_raw_parts(input, 1024) },
        unsafe { BufferArg::from_raw_parts(first.clone(), 1024) },
        unsafe { BufferArg::from_raw_parts(second.clone(), 1024) },
        1,
    );

    for output in [first, second] {
        for way_out in small.take(&output) {
            let err = way_out.expect_err("this was never computed").to_string();
            assert!(err.contains("out of device memory"), "{err}");
        }
    }
}

/// The limit is one for all streams, and dropped buffers count no more.
#[test]
fn a_runtime_takes_no_more_than_its_limit() {
    let small = small_device!(with_limit);
    let has_room = || {
        let buffer = small.client.empty(1 << 20);
        small.client.check([&buffer]).is_ok()
    };
    assert!(has_room());
    small.client.memory_cleanup().unwrap();

    let taken = small.fill();
    let bytes: u64 = taken.iter().map(Handle::size).sum();
    assert!((LIMIT - 32..=LIMIT).contains(&bytes), "{bytes}");
    assert!(!has_room());
    std::thread::scope(|scope| assert!(!scope.spawn(has_room).join().unwrap()));

    drop(taken);
    small.client.memory_cleanup().unwrap();
    assert!(has_room());
}

/// Every launch needs a little memory for its arguments as well.
#[test]
fn a_full_device_still_has_room_for_the_arguments_of_a_launch() {
    let small = small_device!(with_limit);
    let input = small.filled(1024, 0);
    let output = small.filled(1024, u32::MAX);
    let other = small.filled(1024, u32::MAX);
    small.client.flush().unwrap();
    let _taken = small.fill();

    // The first launches of all, so there is no page for arguments yet. Each has its own amount,
    // so one that read the arguments of another would show.
    let mut last = &input;
    for amount in 1..=100 {
        let next = if amount % 2 == 0 { &output } else { &other };
        small.launch_add(last, next, amount);
        last = next;
    }

    let [read, awaited, resource, checked] = small.take(last);
    assert_eq!(read.unwrap(), vec![5050; 1024]);
    assert_eq!(awaited.unwrap(), vec![5050; 1024]);
    assert!(resource.is_ok());
    assert!(checked.is_ok());
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

/// A recorded launch reads its arguments at every replay, so they need memory of their own.
#[test]
fn a_recording_without_memory_for_arguments_fails_alone() {
    let small = small_device!(with_limit);
    let input = small.filled(1024, 0);
    let output = small.filled(1024, 1);
    small.client.graph_prepare().unwrap();
    small.launch_add(&input, &output, 1);
    assert!(small.client.read_one(output.clone()).is_ok());
    let _taken = small.fill();

    small.client.start_capture().unwrap();
    for amount in 0..100 {
        small.launch_add(&input, &output, amount);
    }
    let err = small.client.stop_capture().err();
    let err = err.expect("a launch is missing").to_string();
    assert!(err.contains("out of device memory"), "{err}");
    assert!(small.client.read_one(output.clone()).is_err());

    small.launch_add(&input, &output, 5);
    let [read, ..] = small.take(&output);
    assert_eq!(read.unwrap(), vec![5; 1024]);
}

/// The pages of a run stay with the runtime for buffers of about the same size, so the next run
/// may need them back.
#[test]
fn a_run_that_filled_the_device_leaves_no_trace() {
    let small = small_device!(with_limit);
    let input = small.filled(WORDS, 1);
    for _ in 0..2 {
        let kept = small.run(&input);
        let fitted = small.fitted(&kept);
        assert!((5..16).contains(&fitted), "{fitted}");
        drop(kept);

        small.compute(16);
        small.compute(20 << 20);
        // Another thread has a stream and pages of its own.
        std::thread::scope(|scope| {
            scope.spawn(|| small.compute(24 << 20));
        });
    }
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

/// The results take all memory before the first launch leaves the queue, and that one needs some
/// for its arguments.
#[test]
fn a_run_that_left_no_memory_for_arguments_has_right_results() {
    let small = small_device!(with_limit);
    let input = small.filled(WORDS, 1);
    small.client.flush().unwrap();
    let mut taken = small.fill();
    let room = 8 * RESULT;
    taken.drain(..room >> 20);

    let run = |()| small.run(&input);
    let kept = small.client.memory_dedicated_allocation((), run);
    assert_eq!(small.fitted(&kept), 8);
    drop((kept, taken));

    small.compute(16);
    small.compute(20 << 20);
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

/// A tune measures the device first. A launch that did nothing is over at once, and would pass for
/// a very fast device.
#[test]
fn a_full_device_is_not_measured() {
    let small = small_device!(with_limit);
    let taken = small.fill();
    let dtype = ElemType::Float(FloatKind::F32);
    let key = ThroughputKey {
        mode: ThroughputMode::Launch,
    };
    let config = LaunchConfig {
        cube_count: 1,
        plane_size: 1,
        cube_dim: CubeDim::new_1d(64),
        vector_size: 1,
    };
    // Not through the cache, which may know this card.
    let compute = || compute_direct::build_kernel(&small.client, dtype, config);
    let launch = || launch_overhead::build_kernel(&small.client, key, config);
    assert_eq!(compute().err(), Some(ThroughputError::Allocation));
    assert_eq!(launch().err(), Some(ThroughputError::Allocation));

    drop(taken);
    for probe in [compute().unwrap(), launch().unwrap()] {
        let rate = ThroughputBenchmarker::sample(probe).ops_per_s();
        assert!(rate.is_finite() && rate > 0.0, "{rate}");
    }
}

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
use cubecl_core::prelude::*;
use cubecl_environment::future::block_on;
use cubecl_server::{
    client::Client,
    runtime::Runtime,
    server::{Handle, ServerError},
};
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
fn nothing_passes_for_a_result_after_a_lost_launch() {
    let small = small_device!(with_limit);
    let input = small.filled(1024, 0);
    let output = small.filled(1024, u32::MAX);
    small.client.flush().unwrap();
    let _taken = small.fill();

    // The first launch of all, so there is no page for arguments yet.
    small.launch_add(&input, &output, 1);

    for way_out in small.take(&output) {
        let err = way_out.expect_err("this was never computed");
        assert!(err.to_string().contains("a launch was lost"), "{err}");
    }
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

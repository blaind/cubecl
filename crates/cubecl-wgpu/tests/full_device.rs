//! An allocation the device has no memory for reaches the caller as an error, and no wrong number.
//!
//! wgpu hands out an invalid buffer then, and tells only the device's uncaptured-error handler,
//! which on a registered device is its owner's. The device drops all work on such a buffer, so
//! whoever takes the result would get whatever its memory held.
//!
//! The devices here may use a small part of the card's memory. The driver counts what this process
//! uses, so other programs keep theirs. SPIR-V kernels need a device that `CubeCL` requested, which
//! takes no budget, and their allocations do not go through wgpu.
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
/// The smallest page of uniforms.
const UNIFORMS: usize = 32 << 10;
const WORDS: usize = BLOCK / size_of::<u32>();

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
    device: wgpu::Device,
    /// What the handler of its owner heard.
    errors: Arc<Mutex<Vec<String>>>,
    _alone: MutexGuard<'static, ()>,
}

impl SmallDevice {
    /// `None` without a Vulkan adapter.
    fn new() -> Option<Self> {
        let alone = MEMORY.lock().unwrap_or_else(PoisonError::into_inner);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
                for_resource_creation: Some(SMALL),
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
        let registered = init_device(setup, RuntimeOptions::default());
        Some(Self {
            client: <WgpuRuntime>::client(&registered),
            device,
            errors,
            _alone: alone,
        })
    }

    /// Take its memory, until there is none for a page of uniforms. `None` if the driver has no
    /// budget to keep to.
    fn fill(&self) -> Option<Vec<wgpu::Buffer>> {
        let mut taken = Vec::new();
        let mut left: usize = 2 << 30;
        for size in [BLOCK, 1 << 20, UNIFORMS] {
            loop {
                left = left.checked_sub(size)?;
                let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: size as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                if block_on(scope.pop()).is_some() {
                    break;
                }
                taken.push(buffer);
            }
        }
        Some(taken)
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
        let output = self.client.empty(BLOCK);
        self.launch_add(input, &output, 1);
        output
    }

    fn filled(&self, words: usize, value: u32) -> Handle {
        self.client
            .create_from_slice(u32::as_bytes(&vec![value; words]))
    }
}

macro_rules! small_device {
    () => {
        match SmallDevice::new() {
            Some(small) => small,
            None => return eprintln!("skipped, because there is no Vulkan adapter"),
        }
    };
}

macro_rules! or_skip {
    ($taken:expr) => {
        match $taken {
            Some(taken) => taken,
            None => return eprintln!("skipped, because this driver has no memory budget"),
        }
    };
}

#[test]
fn only_what_depends_on_a_failed_allocation_fails() {
    let small = small_device!();
    let mut kept = vec![small.filled(WORDS, 0)];
    let mut failed = None;
    // 2 GiB, of which the device gets a few hundred MiB.
    for step in 1..=128 {
        let next = small.plus_one(&kept[step - 1]);
        kept.push(next.clone());
        if step % 8 != 0 {
            continue;
        }
        match small.client.read_one(next) {
            Ok(bytes) => assert!(u32::from_bytes(&bytes).iter().all(|&it| it == step as u32)),
            Err(_) => {
                failed = Some(step);
                break;
            }
        }
    }
    let failed = or_skip!(failed);
    for way_out in small.take(&kept[failed]) {
        let err = way_out.expect_err("this was never computed");
        assert!(err.to_string().contains("out of device memory"), "{err}");
        assert!(!err.is_device_poisoned(), "{err}");
    }

    // What the device computed before is still right.
    let [read, awaited, resource, checked] = small.take(&kept[1]);
    assert_eq!(read.unwrap(), vec![1; WORDS]);
    assert_eq!(awaited.unwrap(), vec![1; WORDS]);
    assert!(resource.is_ok());
    assert!(checked.is_ok());

    // With its memory back, the device goes on.
    kept.truncate(1);
    small.client.memory_cleanup().unwrap();
    let [again, ..] = small.take(&small.plus_one(&kept[0]));
    assert_eq!(again.unwrap(), vec![1; WORDS]);
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

/// Every launch needs a little memory for its arguments as well.
#[test]
fn nothing_passes_for_a_result_after_a_lost_launch() {
    let small = small_device!();
    let input = small.filled(1024, 0);
    let output = small.filled(1024, u32::MAX);
    small.client.flush().unwrap();
    let _taken = or_skip!(small.fill());

    // The first launch of all, so no page of uniforms is there yet.
    small.launch_add(&input, &output, 1);

    for way_out in small.take(&output) {
        let err = way_out.expect_err("this was never computed");
        assert!(err.to_string().contains("a launch was lost"), "{err}");
    }
    assert_eq!(*small.errors.lock().unwrap(), Vec::<String>::new());
}

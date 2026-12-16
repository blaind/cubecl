//! A wgpu device its owner registered through `init_device`.
//!
//! wgpu keeps one uncaptured-error handler and one device-lost callback per
//! device. An engine sharing its device set both long before `CubeCL` runs on
//! it, and they must keep hearing from the device after that: the engine logs
//! its own validation errors and reacts to the device going away. `CubeCL`
//! learns of the loss when the owner forwards it through `report_device_lost`.
#![cfg(not(target_family = "wasm"))]

use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use cubecl_common::profile::TimingMethod;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_environment::future::block_on;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::{
    AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuDeviceKind, WgpuRuntime, WgpuSetup,
    init_device, init_setup, report_device_lost, wgpu,
};

/// A device requested the way `CubeCL` requests its own, which the tests hand over as an
/// engine hands over its setup.
static SETUP: LazyLock<WgpuSetup> = LazyLock::new(|| {
    init_setup::<AutoGraphicsApi>(&WgpuDevice::default(), RuntimeOptions::default())
});

#[cube(launch)]
fn fill(out: &mut [u32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = 7u32;
    }
}

#[test]
fn a_registered_device_keeps_its_owners_callbacks() {
    let setup = SETUP.clone();

    // The owner's callbacks, set before `CubeCL` sees the device. The device-lost one forwards
    // the loss once there is a registered device to forward it to.
    let errors = Arc::new(Mutex::new(Vec::new()));
    let recorded = errors.clone();
    setup.device.on_uncaptured_error(Arc::new(move |error| {
        recorded.lock().unwrap().push(error.to_string());
    }));
    let registered = Arc::new(OnceLock::<WgpuDevice>::new());
    let losses = Arc::new(Mutex::new(Vec::new()));
    let (forward_to, recorded) = (registered.clone(), losses.clone());
    setup.device.set_device_lost_callback(move |kind, message| {
        let reason = format!("{kind:?}: {message}");
        let forwarded = forward_to
            .get()
            .is_some_and(|device| report_device_lost(device, reason.clone()));
        recorded.lock().unwrap().push((reason, forwarded));
    });

    let device = init_device(setup.clone(), RuntimeOptions::default());
    registered.set(device.clone()).unwrap();
    let client = <WgpuRuntime>::client(&device);
    let size = core::mem::size_of::<u32>();

    let launch_fill = |out: &cubecl_core::server::Handle| {
        fill::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(1),
            unsafe { BufferArg::from_raw_parts(out.clone(), 1) },
        );
    };

    let before = client.empty(size);
    launch_fill(&before);
    let bytes = client.read_one(before).expect("the device is healthy");
    assert_eq!(u32::from_bytes(&bytes), &[7]);

    // An error outside any scope reaches the owner's handler, not a panic of ours.
    let _ = setup.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("no usage"),
        size: 4,
        usage: wgpu::BufferUsages::empty(),
        mapped_at_creation: false,
    });
    let errors = errors.lock().unwrap().clone();
    assert_eq!(errors.len(), 1, "got: {errors:?}");
    assert!(errors[0].contains("no usage"), "got: {}", errors[0]);

    setup.device.destroy();
    // `destroy` defers the device-lost notification to the device's next poll.
    let _ = setup.device.poll(wgpu::PollType::wait_indefinitely());
    let losses = losses.lock().unwrap().clone();
    assert_eq!(losses.len(), 1, "the owner hears of the loss: {losses:?}");
    assert!(losses[0].1, "the loss reached the registered device");

    let sync = block_on(client.sync()).expect_err("a sync on a lost device must fail");
    assert!(sync.is_device_poisoned(), "got: {sync}");
    assert!(sync.to_string().contains(&losses[0].0), "got: {sync}");

    let after = client.empty(size);
    launch_fill(&after);
    let read = client
        .read_one(after)
        .expect_err("nothing written after the loss can be trusted");
    assert!(read.is_device_poisoned(), "got: {read}");
}

#[test]
fn only_a_registered_setup_is_reported_lost() {
    assert!(!report_device_lost(&WgpuDevice::default(), "lost"));
    let unregistered = WgpuDevice::new(WgpuDeviceKind::Existing(u32::MAX));
    assert!(!report_device_lost(&unregistered, "lost"));
}

#[test]
fn a_device_without_timestamp_queries_is_timed_on_the_host() {
    // The adapter can time on the device; the device its owner requested does not enable it.
    let adapter = SETUP.adapter.clone();
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("a device without optional features");
    assert!(!device.features().contains(wgpu::Features::TIMESTAMP_QUERY));

    let device = init_device(
        WgpuSetup {
            instance: SETUP.instance.clone(),
            backend: adapter.get_info().backend,
            adapter,
            device,
            queue,
        },
        RuntimeOptions::default(),
    );
    let client = <WgpuRuntime>::client(&device);
    assert_eq!(client.properties().timing_method, TimingMethod::System);
}

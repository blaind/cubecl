//! A device without subgroups, as wgpu has it in a browser: a kernel that needs them is refused
//! before the driver sees it, so that a tuner can run another one.
#![cfg(not(any(target_family = "wasm", target_os = "macos", feature = "spirv")))]

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_environment::{future::block_on, stream::StreamId};
use cubecl_server::{
    client::Client,
    runtime::Runtime,
    server::Handle,
    tune::{CloneInputGenerator, LocalTuner, Tunable, TunableSet, local_tuner},
};
use cubecl_wgpu::{RuntimeOptions, WgpuRuntime, WgpuSetup, init_device, wgpu};

const LENGTH: usize = 64;

#[cube(launch)]
fn double(input: &[u32], out: &mut [u32]) {
    out[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 2;
}

#[cube(launch)]
fn sum_of_plane(input: &[u32], out: &mut [u32]) {
    out[ABSOLUTE_POS] = plane_sum(input[ABSOLUTE_POS]);
}

/// `None` without a Vulkan adapter.
fn client() -> Option<Client> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let setup = WgpuSetup {
        instance,
        backend: adapter.get_info().backend,
        adapter,
        device,
        queue,
    };
    let device = init_device(setup, RuntimeOptions::default());
    Some(<WgpuRuntime>::client(&device))
}

type Launch = fn(&Client, &Handle, &Handle);

fn launch_double(client: &Client, input: &Handle, output: &Handle) {
    double::launch(
        client,
        CubeCount::new_single(),
        CubeDim::new_1d(LENGTH as u32),
        unsafe { BufferArg::from_raw_parts(input.clone(), LENGTH) },
        unsafe { BufferArg::from_raw_parts(output.clone(), LENGTH) },
    );
}

fn launch_sum(client: &Client, input: &Handle, output: &Handle) {
    sum_of_plane::launch(
        client,
        CubeCount::new_single(),
        CubeDim::new_1d(LENGTH as u32),
        unsafe { BufferArg::from_raw_parts(input.clone(), LENGTH) },
        unsafe { BufferArg::from_raw_parts(output.clone(), LENGTH) },
    );
}

#[test]
fn a_guess_passes_over_a_kernel_that_the_device_cannot_run() {
    static TUNER: LocalTuner<String, String> = local_tuner!("no-subgroups");
    let Some(client) = client() else {
        return eprintln!("skipped, because there is no Vulkan adapter");
    };
    let input = client.create_from_slice(u32::as_bytes(&[3; LENGTH]));
    let output = client.empty(LENGTH * size_of::<u32>());
    launch_sum(&client, &input, &output);
    let err = client.read_one(output).expect_err("there are no subgroups");
    assert!(err.to_string().contains("needs subgroups"), "{err}");

    let id = "test".to_string();
    let set = TUNER.init(&id, || {
        let tunable = |name: &str, launch: Launch| {
            Tunable::new(
                name,
                move |(client, input, output): (Client, Handle, Handle)| {
                    launch(&client, &input, &output);
                    Ok::<(), String>(())
                },
            )
        };
        let key = |_: &(Client, Handle, Handle)| "key".to_string();
        TunableSet::<String, (Client, Handle, Handle), ()>::new(key, CloneInputGenerator)
            .with(tunable("double", launch_double))
            .with(tunable("sum_of_plane", launch_sum))
    });
    for _ in 0..2 {
        let output = client.empty(LENGTH * size_of::<u32>());
        let inputs = (client.clone(), input.clone(), output.clone());
        let untuned = StreamId::current().untuned();
        untuned.executes(|| TUNER.execute(&id, &client, set.clone(), inputs));
        let bytes = client.read_one(output).unwrap();
        assert_eq!(u32::from_bytes(&bytes), [6; LENGTH]);
    }
}

//! A buffer another wgpu user allocated, registered as a handle and used in place.
//!
//! Each test registers the shared setup as a runtime of its own, the way an engine hands its
//! device and queue over, so the memory each one reports is its own.
#![cfg(not(target_family = "wasm"))]

use std::num::NonZeroU64;
use std::sync::{Arc, LazyLock};

use cubecl_common::bytes::Bytes;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::server::Handle;
use cubecl_environment::future::block_on;
use cubecl_server::client::Client;
use cubecl_server::memory_management::{ExternalRelease, MemoryPoolReport, MemoryScope};
use cubecl_server::runtime::Runtime;
use cubecl_server::server::{IoError, ServerError};
use cubecl_wgpu::{
    AutoCompiler, AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuResource, WgpuRuntime,
    WgpuServer, WgpuSetup, wgpu,
};

type Server = WgpuServer<AutoCompiler>;

const LEN: usize = 64;
const VIEW: u64 = (LEN * size_of::<f32>()) as u64;
/// A multiple of every storage offset alignment WebGPU allows.
const OFFSET: u64 = 256;
/// An allocation large enough for a page of its own.
const PAGE: usize = 16 << 20;
/// What an external buffer needs: kernels bind it, reads copy out of it, writes copy into it.
const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

static SETUP: LazyLock<WgpuSetup> = LazyLock::new(|| {
    cubecl_wgpu::try_init_setup::<AutoGraphicsApi>(
        &WgpuDevice::default(),
        RuntimeOptions::default(),
    )
    .expect("a wgpu device to share")
});

/// A runtime of its own on the shared device and queue.
fn runtime() -> (&'static WgpuSetup, WgpuDevice) {
    let setup = &*SETUP;
    let device = cubecl_wgpu::try_init_device(setup.clone(), RuntimeOptions::default())
        .expect("the setup registers");
    (setup, device)
}

/// Stands for the owner's claim on a buffer, which an engine may recycle once released.
struct Lease;

#[cube(launch)]
fn double(values: &mut [f32]) {
    if ABSOLUTE_POS < values.len() {
        values[ABSOLUTE_POS] *= 2.0;
    }
}

fn buffer(setup: &WgpuSetup, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    setup.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("external"),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Every byte of `buffer`, read by the owner through wgpu.
fn owner_read(setup: &WgpuSetup, buffer: &wgpu::Buffer) -> Vec<f32> {
    let staging = self::buffer(
        setup,
        buffer.size(),
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let mut encoder = setup.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    setup.queue.submit([encoder.finish()]);

    staging.slice(..).map_async(wgpu::MapMode::Read, |result| {
        result.expect("the staging buffer maps")
    });
    setup
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .expect("the device finishes");
    let bytes = staging.slice(..).get_mapped_range().unwrap();
    bytes
        .chunks_exact(size_of::<f32>())
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn external_pool(client: &Client) -> MemoryPoolReport {
    let report = client.memory_report(MemoryScope::Device);
    assert_eq!(report.streams.len(), 1, "one stream registered and used");
    report.streams[0].pools.external.clone()
}

/// The bytes the runtime reserves for its own allocations: every pool but the external one.
fn runtime_bytes_reserved(client: &Client) -> u64 {
    let report = client.memory_report(MemoryScope::Device);
    report
        .streams
        .iter()
        .flat_map(|stream| {
            let pools = &stream.pools;
            pools
                .dynamic
                .iter()
                .chain([&pools.persistent, &pools.dedicated])
        })
        .map(|pool| pool.usage.bytes_reserved)
        .sum()
}

/// The values the tests start from, and what one launch of `double` makes of them.
fn values() -> (Vec<f32>, Vec<f32>) {
    let values: Vec<f32> = (0..LEN).map(|i| i as f32).collect();
    let doubled = values.iter().map(|value| value * 2.0).collect();
    (values, doubled)
}

/// Doubles the `LEN` values `handle` holds, in place.
fn double_in_place(client: &Client, handle: &Handle) {
    double::launch(
        client,
        CubeCount::new_single(),
        CubeDim::new_1d(LEN as u32),
        unsafe { BufferArg::from_raw_parts(handle.clone(), LEN) },
    );
}

/// A view of `VIEW` bytes that its owner filled, ready to register with a client.
///
/// On WGSL the view is a buffer of its own, made through wgpu. SPIR-V kernels reach buffers by
/// device address, which no buffer wgpu makes carries, so there the view is a slice of a page
/// another runtime allocated, registered with that page's address. The page stays allocated
/// while the view lives.
struct OwnedView {
    buffer: wgpu::Buffer,
    offset: u64,
    address: Option<NonZeroU64>,
    _page: Option<Handle>,
}

impl OwnedView {
    fn new(setup: &WgpuSetup, client: &Client, values: &[f32]) -> Self {
        if client.name() != "wgpu<spirv>" {
            let buffer = buffer(setup, VIEW, USAGE);
            setup.queue.write_buffer(&buffer, 0, f32::as_bytes(values));
            setup.queue.submit([]);
            return Self {
                buffer,
                offset: 0,
                address: None,
                _page: None,
            };
        }
        let (_, device) = runtime();
        let owner = <WgpuRuntime>::client(&device);
        let page = owner.create_from_slice(f32::as_bytes(values));
        block_on(owner.sync()).expect("the owner's write lands");
        let resource = owner
            .get_resource::<Server>(page.clone())
            .expect("the owner's page resolves");
        let view = resource.resource();
        assert!(
            view.address.is_some(),
            "a SPIR-V runtime's page carries its device address"
        );
        Self {
            buffer: view.buffer.clone(),
            offset: view.offset,
            address: view.address,
            _page: Some(page),
        }
    }

    /// The view as a resource to register, with `lease` as the owner's claim.
    fn resource(&self, lease: Arc<Lease>) -> WgpuResource {
        let mut resource = WgpuResource::from_external_buffer_with_retention(
            self.buffer.clone(),
            self.offset,
            VIEW,
            lease,
        );
        resource.address = self.address;
        resource
    }

    /// The view's values, read by the owner through wgpu.
    fn read(&self, setup: &WgpuSetup) -> Vec<f32> {
        let start = self.offset as usize / size_of::<f32>();
        owner_read(setup, &self.buffer)[start..start + LEN].to_vec()
    }
}

/// Whether kernels here address buffers by device address, which no buffer wgpu allocates
/// carries; if so, check that registering `buffer` as it is gets refused.
fn refused_without_address(client: &Client, buffer: &wgpu::Buffer) -> bool {
    if client.name() != "wgpu<spirv>" {
        return false;
    }
    let result = client.register_external::<Server>(WgpuResource::from_external_buffer(
        buffer.clone(),
        0,
        VIEW,
    ));
    assert!(
        matches!(
            result,
            Err(ServerError::Io(IoError::InvalidResource { .. }))
        ),
        "{result:?}"
    );
    true
}

#[test]
fn a_registered_buffer_is_read_and_written_in_place() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);

    // A view in the middle of the owner's buffer, which the runtime must leave alone around it.
    let size = OFFSET + VIEW + OFFSET;
    let buffer = buffer(setup, size, USAGE);
    let mut owned = vec![-1.0f32; size as usize / size_of::<f32>()];
    let view = OFFSET as usize / size_of::<f32>()..(OFFSET + VIEW) as usize / size_of::<f32>();
    for (i, value) in owned[view.clone()].iter_mut().enumerate() {
        *value = i as f32;
    }
    setup
        .queue
        .write_buffer(&buffer, 0, f32::as_bytes(owned.as_slice()));
    setup.queue.submit([]);
    if refused_without_address(&client, &buffer) {
        return;
    }

    let handle = client
        .register_external::<Server>(WgpuResource::from_external_buffer(
            buffer.clone(),
            OFFSET,
            VIEW,
        ))
        .expect("a valid view registers");
    assert_eq!(handle.size(), VIEW);

    let resource = client
        .get_resource::<Server>(handle.clone())
        .expect("the handle resolves");
    assert!(
        resource.resource().buffer == buffer,
        "the same buffer, not a copy"
    );
    assert_eq!(resource.resource().offset, OFFSET);
    assert_eq!(resource.resource().size, VIEW);
    drop(resource);

    let read = client.read_one(handle.clone()).expect("the owner's data");
    assert_eq!(f32::from_bytes(&read), &owned[view.clone()]);

    double::launch(
        &client,
        CubeCount::new_single(),
        CubeDim::new_1d(LEN as u32),
        unsafe { BufferArg::from_raw_parts(handle.clone(), LEN) },
    );
    let doubled: Vec<f32> = owned[view.clone()]
        .iter()
        .map(|value| value * 2.0)
        .collect();
    let read = client
        .read_one(handle.clone())
        .expect("the kernel wrote it");
    assert_eq!(f32::from_bytes(&read), doubled.as_slice());

    let mut expected = owned.clone();
    expected[view.clone()].copy_from_slice(&doubled);
    assert_eq!(
        owner_read(setup, &buffer),
        expected,
        "the kernel wrote in place"
    );

    let written: Vec<f32> = (0..LEN).map(|i| 100.0 + i as f32).collect();
    client.write(
        &handle,
        Bytes::from_bytes_vec(f32::as_bytes(&written).to_vec()),
    );
    block_on(client.sync()).expect("the write lands");
    expected[view].copy_from_slice(&written);
    assert_eq!(
        owner_read(setup, &buffer),
        expected,
        "the write landed in place"
    );

    let pool = external_pool(&client);
    assert_eq!(pool.pages, 1);
    assert_eq!(pool.usage.bytes_in_use, VIEW);
    let report = client.memory_report(MemoryScope::Device);
    assert_eq!(
        report.streams[0].pools.usage().number_allocs,
        1,
        "nothing else allocated"
    );
}

#[test]
fn a_released_buffer_goes_back_with_its_retention() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let buffer = buffer(setup, VIEW, USAGE);
    if refused_without_address(&client, &buffer) {
        return;
    }
    let lease = Arc::new(Lease);
    let retained = Arc::downgrade(&lease);

    let handle = client
        .register_external::<Server>(WgpuResource::from_external_buffer_with_retention(
            buffer.clone(),
            0,
            VIEW,
            lease,
        ))
        .expect("a valid view registers");
    double::launch(
        &client,
        CubeCount::new_single(),
        CubeDim::new_1d(LEN as u32),
        unsafe { BufferArg::from_raw_parts(handle.clone(), LEN) },
    );

    client.memory_cleanup().unwrap();
    assert!(retained.upgrade().is_some(), "the handle holds the buffer");

    let binding = handle.binding();
    client.memory_cleanup().unwrap();
    assert!(retained.upgrade().is_some(), "a binding holds the buffer");
    drop(binding);

    // Nothing holds it now, but a reservation's periodic cleanup leaves it be.
    let scratch = client.empty(VIEW as usize);
    client.read_one(scratch).expect("the reservation ran");
    assert!(
        retained.upgrade().is_some(),
        "only an explicit cleanup releases it"
    );
    assert_eq!(external_pool(&client).usage.bytes_in_use, 0);
    assert_eq!(external_pool(&client).usage.bytes_reserved, VIEW);

    client.memory_cleanup().unwrap();
    assert!(retained.upgrade().is_none(), "the cleanup handed it back");
    let pool = external_pool(&client);
    assert_eq!(pool.pages, 0);
    assert_eq!(pool.pages_peak, 1);
    assert_eq!(pool.usage.bytes_reserved, 0);

    // The buffer is still the owner's to use.
    assert_eq!(owner_read(setup, &buffer), vec![0.0; LEN]);
}

/// Releasing unused external storage runs the work queued on a registration and hands back the
/// registrations nothing holds once that work reached the queue, keeps the ones a handle holds,
/// and leaves the runtime's own memory where it was, while a memory cleanup empties it.
#[test]
fn releasing_unused_registrations_leaves_the_pools_alone() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let (values, doubled) = values();
    let released = OwnedView::new(setup, &client, &values);
    let kept = OwnedView::new(setup, &client, &values);
    let released_lease = Arc::new(Lease);
    let released_claim = Arc::downgrade(&released_lease);
    let kept_lease = Arc::new(Lease);
    let kept_claim = Arc::downgrade(&kept_lease);

    // The runtime's own memory: an allocation it keeps, which a launch also warms the kernel and
    // its metadata up on, and a page it no longer uses, which only an explicit cleanup hands back.
    let own = client.create_from_slice(f32::as_bytes(&values));
    double_in_place(&client, &own);
    let freed = client.empty(PAGE);
    block_on(client.sync()).expect("the warm-up lands");
    drop(freed);

    let handle = client
        .register_external::<Server>(released.resource(released_lease))
        .expect("a valid view registers");
    let kept_handle = client
        .register_external::<Server>(kept.resource(kept_lease))
        .expect("a valid view registers");
    let reserved = runtime_bytes_reserved(&client);
    // Both launches stay queued until a call runs the stream: the queued one holds the
    // registration whose handle is gone.
    double_in_place(&client, &handle);
    double_in_place(&client, &kept_handle);
    drop(handle);

    let outcome = client
        .release_unused_external()
        .expect("nothing records a graph");
    assert_eq!(
        outcome,
        ExternalRelease {
            released: 1,
            remaining: 1
        }
    );
    assert!(
        released_claim.upgrade().is_none(),
        "nothing held the registration"
    );
    assert!(
        kept_claim.upgrade().is_some(),
        "a handle holds the registration"
    );
    assert_eq!(
        released.read(setup),
        doubled,
        "the launch reached the queue before the buffer went back"
    );
    assert_eq!(
        runtime_bytes_reserved(&client),
        reserved,
        "the runtime's pages stay"
    );
    let pool = external_pool(&client);
    assert_eq!(pool.pages, 1);
    assert_eq!(pool.usage.bytes_reserved, VIEW);

    let read = client
        .read_one(kept_handle.clone())
        .expect("the kernel wrote it");
    assert_eq!(f32::from_bytes(&read), doubled.as_slice());
    let read = client.read_one(own).expect("the runtime kept its own data");
    assert_eq!(f32::from_bytes(&read), doubled.as_slice());

    drop(kept_handle);
    let outcome = client
        .release_unused_external()
        .expect("nothing records a graph");
    assert_eq!(
        outcome,
        ExternalRelease {
            released: 1,
            remaining: 0
        }
    );
    assert!(
        kept_claim.upgrade().is_none(),
        "released once its handle went"
    );
    assert_eq!(external_pool(&client).pages, 0);
    assert_eq!(
        client.release_unused_external().expect("nothing records"),
        ExternalRelease::default(),
        "each registration goes back once"
    );
    assert_eq!(kept.read(setup), doubled, "the owner's data, in place");

    client.memory_cleanup().unwrap();
    assert!(
        runtime_bytes_reserved(&client) < reserved,
        "a memory cleanup hands the unused page back"
    );
}

/// A graph holds the registrations it recorded. A release while it records is refused as "retry
/// later" and hands back nothing, and once sealed, the graph keeps its registration until it is
/// dropped.
#[test]
fn a_graph_keeps_its_registration_until_dropped() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let (values, doubled) = values();
    let quadrupled: Vec<f32> = doubled.iter().map(|value| value * 2.0).collect();
    let recorded = OwnedView::new(setup, &client, &values);
    let unused = OwnedView::new(setup, &client, &values);
    let recorded_lease = Arc::new(Lease);
    let recorded_claim = Arc::downgrade(&recorded_lease);
    let unused_lease = Arc::new(Lease);
    let unused_claim = Arc::downgrade(&unused_lease);

    let handle = client
        .register_external::<Server>(recorded.resource(recorded_lease))
        .expect("a valid view registers");
    drop(
        client
            .register_external::<Server>(unused.resource(unused_lease))
            .expect("a valid view registers"),
    );

    client.graph_prepare().expect("the graph prepares");
    double_in_place(&client, &handle);
    let read = client
        .read_one(handle.clone())
        .expect("the warm-up run lands");
    assert_eq!(f32::from_bytes(&read), doubled.as_slice());
    client.start_capture().expect("the capture starts");
    double_in_place(&client, &handle);
    let refused = client.release_unused_external();
    let graph = client.stop_capture().expect("the recording seals");
    assert!(
        matches!(refused, Err(ServerError::GraphRecording { .. })),
        "{refused:?}"
    );
    assert!(
        unused_claim.upgrade().is_some(),
        "a refused release hands nothing back"
    );

    unsafe { graph.replay() }.expect("the replay enqueues");
    let read = client.read_one(handle.clone()).expect("the replay lands");
    assert_eq!(f32::from_bytes(&read), quadrupled.as_slice());

    drop(handle);
    let outcome = client
        .release_unused_external()
        .expect("nothing records a graph");
    assert_eq!(
        outcome,
        ExternalRelease {
            released: 1,
            remaining: 1
        },
        "the retry hands back what the refusal kept"
    );
    assert!(unused_claim.upgrade().is_none(), "nothing held it");
    assert!(
        recorded_claim.upgrade().is_some(),
        "the graph holds its registration"
    );

    drop(graph);
    let outcome = client
        .release_unused_external()
        .expect("nothing records a graph");
    assert_eq!(
        outcome,
        ExternalRelease {
            released: 1,
            remaining: 0
        }
    );
    assert!(
        recorded_claim.upgrade().is_none(),
        "released once the graph went"
    );
    assert_eq!(recorded.read(setup), quadrupled);
}

/// The owner's data is not the runtime's to overwrite: no handle of a registration, even one held
/// alone, is mutable in place, which is what lets an operation write its output over an input. A
/// write aimed at the registration still lands, and dropping its last handle still releases it.
#[test]
fn a_registered_buffer_is_never_mutable_in_place() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let buffer = buffer(setup, VIEW, USAGE);
    if refused_without_address(&client, &buffer) {
        return;
    }
    let lease = Arc::new(Lease);
    let retained = Arc::downgrade(&lease);

    let handle = client
        .register_external::<Server>(WgpuResource::from_external_buffer_with_retention(
            buffer.clone(),
            0,
            VIEW,
            lease,
        ))
        .expect("a valid view registers");
    assert!(!handle.can_mut(), "the registration's only handle");
    let clone = handle.clone();
    drop(handle);
    assert!(!clone.can_mut(), "a clone left on its own");
    let upper = clone.offset_start(VIEW / 2);
    assert!(!upper.can_mut(), "a view into it");

    let scratch = client.empty(VIEW as usize);
    block_on(client.sync()).expect("the reservation lands");
    assert!(scratch.can_mut(), "the runtime's own allocation still is");

    let written: Vec<f32> = (0..LEN / 2).map(|i| 100.0 + i as f32).collect();
    client.write(
        &upper,
        Bytes::from_bytes_vec(f32::as_bytes(&written).to_vec()),
    );
    block_on(client.sync()).expect("the write lands");
    let mut expected = vec![0.0; LEN];
    expected[LEN / 2..].copy_from_slice(&written);
    assert_eq!(
        owner_read(setup, &buffer),
        expected,
        "the write landed in place"
    );

    drop(upper);
    client.memory_cleanup().unwrap();
    assert!(
        retained.upgrade().is_none(),
        "the cleanup handed it back once its last handle was dropped"
    );
}

#[test]
fn an_invalid_view_is_refused() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let usable = buffer(setup, 2 * OFFSET, USAGE);
    let without = |usage: wgpu::BufferUsages| buffer(setup, 2 * OFFSET, USAGE.difference(usage));
    // Two bytes past the offset: a view of both binds a whole word.
    let short = buffer(setup, OFFSET + 2, USAGE);

    // Without COPY_SRC a read, and without COPY_DST a write, would fail inside wgpu, on the
    // device thread: both are refused here instead.
    let views = [
        ("empty", usable.clone(), 0, 0, "must not be empty"),
        (
            "no STORAGE",
            without(wgpu::BufferUsages::STORAGE),
            0,
            VIEW,
            "lacks BufferUsages(STORAGE)",
        ),
        (
            "no COPY_SRC",
            without(wgpu::BufferUsages::COPY_SRC),
            0,
            VIEW,
            "lacks BufferUsages(COPY_SRC)",
        ),
        (
            "no COPY_DST",
            without(wgpu::BufferUsages::COPY_DST),
            0,
            VIEW,
            "lacks BufferUsages(COPY_DST)",
        ),
        (
            "misaligned offset",
            usable.clone(),
            4,
            VIEW,
            "not a multiple",
        ),
        (
            "past the end",
            usable,
            OFFSET,
            2 * OFFSET,
            "exceeds the buffer",
        ),
        (
            "rounded past the end",
            short,
            OFFSET,
            2,
            "exceeds the buffer",
        ),
    ];
    for (case, buffer, offset, size, why) in views {
        let lease = Arc::new(Lease);
        let retained = Arc::downgrade(&lease);
        let result = client.register_external::<Server>(
            WgpuResource::from_external_buffer_with_retention(buffer, offset, size, lease),
        );
        match result {
            Err(ServerError::Io(IoError::InvalidResource { reason, .. })) => {
                assert!(reason.to_string().contains(why), "{case}: {reason}")
            }
            other => panic!("{case}: {other:?}"),
        }
        assert!(retained.upgrade().is_none(), "{case}: nothing kept");
    }

    let pool = external_pool(&client);
    assert_eq!(pool.pages_peak, 0, "nothing registered");
}

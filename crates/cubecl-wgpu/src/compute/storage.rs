use cubecl_core::server::IoError;
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashMap;
use cubecl_server::storage::{ComputeStorage, StorageHandle, StorageId, StorageUtilization};
use std::{
    any::Any,
    num::NonZeroU64,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use wgpu::BufferUsages;

/// The usages an external buffer needs: kernels bind it, reads copy out of it and writes copy
/// into it.
const EXTERNAL_USAGES: BufferUsages = BufferUsages::STORAGE
    .union(BufferUsages::COPY_SRC)
    .union(BufferUsages::COPY_DST);

/// Minimum buffer size in bytes. The WebGPU spec requires buffer sizes > 0, and shaders
/// declare typed arrays (e.g. `array<vec4<f32>>`) that impose a minimum binding size.
/// 32 bytes covers the largest possible binding type (`vec4<f64>`).
const MIN_BUFFER_SIZE: u64 = 32;

/// The memory that a runtime may take from its device, over all its streams.
#[derive(Debug, Clone, Default)]
pub(crate) struct MemoryLimit {
    max: Option<u64>,
    taken: Arc<AtomicU64>,
}

impl MemoryLimit {
    pub(crate) fn new(max: Option<u64>) -> Self {
        Self {
            max,
            taken: Arc::default(),
        }
    }

    fn take(&self, size: u64) -> Result<(), IoError> {
        let max = self.max.unwrap_or(u64::MAX);
        self.taken
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |taken| {
                taken.checked_add(size).filter(|&taken| taken <= max)
            })
            .map(|_| ())
            .map_err(|_| IoError::OutOfMemory {
                size,
                backtrace: BackTrace::capture(),
            })
    }

    fn give_back(&self, size: u64) {
        self.taken.fetch_sub(size, Ordering::Relaxed);
    }
}

/// Buffer storage for wgpu.
pub struct WgpuStorage {
    memory: HashMap<StorageId, WgpuMemory>,
    /// Buffers registered from outside, which stay their owners' memory.
    external: HashMap<StorageId, WgpuMemory>,
    /// The bytes `memory` holds.
    allocated: u64,
    /// What `memory` counts against.
    limit: MemoryLimit,
    device: wgpu::Device,
    buffer_usages: BufferUsages,
    mem_alignment: usize,
    #[allow(unused, reason = "keep it simple")]
    vk_storage: bool,
}

impl core::fmt::Debug for WgpuStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(format!("WgpuStorage {{ device: {:?} }}", self.device).as_str())
    }
}

/// The owner of an external buffer, kept alive while the runtime may still use the buffer.
pub(crate) type Retention = Arc<dyn Any + Send + Sync>;

/// A buffer's persistent host mapping. Crate private: writes through it need an idle queue.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HostPtr(pub(crate) NonNull<u8>);

// SAFETY: Only the stream owning the buffer writes through it.
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

/// The memory resource that can be allocated for wgpu.
#[derive(new, Debug, Clone)]
pub struct WgpuResource {
    /// The wgpu buffer.
    pub buffer: wgpu::Buffer,
    /// The buffer device address, if supported
    pub address: Option<NonZeroU64>,
    /// The buffer host mapping, if host visible.
    #[new(default)]
    pub(crate) host_ptr: Option<HostPtr>,
    /// The buffer offset.
    pub offset: u64,
    /// The size of the resource.
    ///
    /// # Notes
    ///
    /// The result considers the offset.
    pub size: u64,
    /// The owner of an external buffer, which every view of it keeps alive.
    #[new(default)]
    pub(crate) retention: Option<Retention>,
}

/// The memory that can be allocated for wgpu.
#[derive(new, Debug)]
pub struct WgpuMemory {
    /// The wgpu buffer.
    pub buffer: wgpu::Buffer,
    /// The buffer device address, if supported
    pub address: Option<NonZeroU64>,
    /// The buffer host mapping, if host visible.
    #[new(default)]
    pub(crate) host_ptr: Option<HostPtr>,
    /// The owner of an external buffer, released with the memory.
    #[new(default)]
    pub(crate) retention: Option<Retention>,
}

impl WgpuResource {
    /// A view of `size` bytes at `offset` in a buffer allocated outside the runtime, to register
    /// with [`Client::register_external`](cubecl_server::client::Client::register_external).
    ///
    /// The buffer must come from the client's [`wgpu::Device`] and have
    /// [`STORAGE`](BufferUsages::STORAGE), [`COPY_SRC`](BufferUsages::COPY_SRC) and
    /// [`COPY_DST`](BufferUsages::COPY_DST) usage, for kernels, reads and writes, and `offset`
    /// must be a multiple of the device's memory alignment.
    ///
    /// Where kernels address buffers by device address (the SPIR-V compiler), a view without one
    /// is refused: set [`address`](Self::address) to the buffer's device address.
    pub fn from_external_buffer(buffer: wgpu::Buffer, offset: u64, size: u64) -> Self {
        Self::new(buffer, None, offset, size)
    }

    /// Like [`from_external_buffer`](Self::from_external_buffer), keeping `retention` alive
    /// until the runtime hands the buffer back.
    ///
    /// Holding a [`wgpu::Buffer`] keeps the buffer, not the owner's claim on it: an engine may
    /// hand a buffer it considers free to someone else. `retention` stands for that claim. The
    /// runtime drops it once the registered handle and every binding derived from it are gone,
    /// the work queued against the buffer was submitted, and a
    /// [memory cleanup](cubecl_server::client::Client::memory_cleanup) or
    /// [`release_unused_external`](cubecl_server::client::Client::release_unused_external)
    /// released it.
    pub fn from_external_buffer_with_retention<T: Send + Sync + 'static>(
        buffer: wgpu::Buffer,
        offset: u64,
        size: u64,
        retention: Arc<T>,
    ) -> Self {
        Self {
            retention: Some(retention),
            ..Self::from_external_buffer(buffer, offset, size)
        }
    }

    /// Return the binding view of the buffer.
    pub fn as_wgpu_bind_resource(&self) -> wgpu::BindingResource<'_> {
        // wgpu enforces 4-byte alignment for buffer binding sizes per the WebGPU spec.
        // - https://github.com/gfx-rs/wgpu/pull/8041
        //
        // This padding is safe because:
        // 1. In checked mode, bounds checks prevent reading beyond the logical size.
        // 2. In unchecked mode, OOB access is already undefined behavior.
        //
        // For zero-sized resources, pass None (use rest of buffer from offset).
        // The allocator guarantees the buffer is at least MIN_BUFFER_SIZE bytes.
        let size = NonZeroU64::new(self.size.next_multiple_of(4));

        let binding = wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size,
        };
        wgpu::BindingResource::Buffer(binding)
    }
}

/// Keeps actual wgpu buffer references in a hashmap with ids as key.
impl WgpuStorage {
    /// Create a new storage on the given [device](wgpu::Device).
    pub fn new(
        mem_alignment: usize,
        device: wgpu::Device,
        usages: BufferUsages,
        vk_storage: bool,
    ) -> Self {
        Self {
            memory: HashMap::new(),
            external: HashMap::new(),
            allocated: 0,
            limit: MemoryLimit::default(),
            device,
            buffer_usages: usages,
            mem_alignment,
            vk_storage,
        }
    }

    /// Fail an allocation beyond `limit`, which other storages may share.
    pub(crate) fn with_limit(mut self, limit: MemoryLimit) -> Self {
        self.limit = limit;
        self
    }
}

impl Drop for WgpuStorage {
    fn drop(&mut self) {
        self.limit.give_back(self.allocated);
    }
}

impl ComputeStorage for WgpuStorage {
    type Resource = WgpuResource;

    fn alignment(&self) -> usize {
        self.mem_alignment
    }

    fn get(&mut self, handle: &StorageHandle) -> Result<Self::Resource, IoError> {
        let memory = self
            .memory
            .get(&handle.id)
            .or_else(|| self.external.get(&handle.id))
            .ok_or_else(|| IoError::StorageHandleNotFound {
                reason: format!("{} in the wgpu buffer storage", handle.id).into(),
                backtrace: BackTrace::capture(),
            })?;
        Ok(WgpuResource {
            host_ptr: memory.host_ptr,
            retention: memory.retention.clone(),
            ..WgpuResource::new(
                memory.buffer.clone(),
                memory.address,
                handle.offset(),
                handle.size(),
            )
        })
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip(self, size))
    )]
    fn alloc(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let id = StorageId::new();

        let alloc_size = size.max(MIN_BUFFER_SIZE);

        self.limit.take(alloc_size)?;
        let memory = self
            .create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: alloc_size,
                usage: self.buffer_usages,
                mapped_at_creation: false,
            })
            .inspect_err(|_| self.limit.give_back(alloc_size))?;

        self.memory.insert(id, memory);
        self.allocated += alloc_size;
        Ok(StorageHandle::new(
            id,
            StorageUtilization { offset: 0, size },
        ))
    }

    fn register_external(&mut self, resource: Self::Resource) -> Result<StorageHandle, IoError> {
        // Writes through a host mapping assume the runtime owns the buffer, so an external one
        // always takes the queue.
        let WgpuResource {
            buffer,
            address,
            host_ptr: _,
            offset,
            size,
            retention,
        } = resource;

        if size == 0 {
            return Err(invalid("an external buffer view must not be empty".into()));
        }
        let missing = EXTERNAL_USAGES.difference(buffer.usage());
        if !missing.is_empty() {
            return Err(invalid(format!(
                "an external buffer needs {EXTERNAL_USAGES:?} usage, and lacks {missing:?}"
            )));
        }
        if !offset.is_multiple_of(self.mem_alignment as u64) {
            return Err(invalid(format!(
                "external buffer offset {offset} is not a multiple of {} bytes",
                self.mem_alignment
            )));
        }
        // Bound the way `as_wgpu_bind_resource` binds it: rounded up to whole words.
        let binding_size = size
            .checked_next_multiple_of(4)
            .ok_or_else(|| invalid(format!("external buffer view of {size} bytes overflows")))?;
        let binding_limit = self.device.limits().max_storage_buffer_binding_size;
        if binding_size > binding_limit {
            return Err(invalid(format!(
                "external buffer view of {binding_size} bytes exceeds the device's storage \
                 binding limit of {binding_limit} bytes"
            )));
        }
        let end = offset.checked_add(binding_size);
        if end.is_none_or(|end| end > buffer.size()) {
            return Err(invalid(format!(
                "external buffer view of {binding_size} bytes at offset {offset} exceeds the \
                 buffer's {} bytes",
                buffer.size()
            )));
        }
        // SPIR-V kernels reach every buffer through its device address, which a buffer wgpu
        // allocated does not have.
        if self.vk_storage && address.is_none() {
            return Err(invalid(
                "kernels on this device address buffers by device address, which the external \
                 buffer does not carry"
                    .into(),
            ));
        }

        let id = StorageId::new();
        self.external.insert(
            id,
            WgpuMemory {
                buffer,
                address,
                host_ptr: None,
                retention,
            },
        );
        Ok(StorageHandle::new(id, StorageUtilization { offset, size }))
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip(self)))]
    fn dealloc(&mut self, id: StorageId) {
        if let Some(memory) = self.memory.remove(&id) {
            self.allocated -= memory.buffer.size();
            self.limit.give_back(memory.buffer.size());
        } else {
            // Forgetting an external buffer hands it back to its owner.
            self.external.remove(&id);
        }
    }

    fn flush(&mut self) {
        // We don't wait for dealloc
    }

    fn bytes_allocated(&self) -> u64 {
        self.allocated
    }
}

fn invalid(reason: String) -> IoError {
    IoError::InvalidResource {
        reason: reason.into(),
        backtrace: BackTrace::capture(),
    }
}

impl WgpuStorage {
    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> Result<WgpuMemory, IoError> {
        // wgpu currently doesn't expose this, even though it's used internally for acceleration
        // structures. While we could use the acceleration structure input flag, that would
        // then require ray tracing to be supported. So we need to allocate manually, then import
        // the native buffer into wgpu using `from_raw_managed`.
        // This actually skips some of the buffer batching stuff we don't really want in `gpu_allocator`.
        #[cfg(feature = "spirv")]
        if self.vk_storage {
            return crate::backend::vulkan::create_storage_buffer(&self.device, desc);
        }
        Ok(WgpuMemory::new(
            create_wgpu_buffer(&self.device, desc)?,
            None,
        ))
    }
}

/// Creates a buffer, or on native returns [`IoError::OutOfMemory`] when the device has no room
/// for it.
///
/// wgpu hands out an invalid buffer then, and tells only the device's uncaptured-error handler.
/// The device drops every submission that names such a buffer, with all the other work in it, so a
/// read of that work's outputs returns whatever they held before.
fn create_wgpu_buffer(
    device: &wgpu::Device,
    desc: &wgpu::BufferDescriptor<'_>,
) -> Result<wgpu::Buffer, IoError> {
    // A browser reports the failure asynchronously, to the uncaptured-error handler.
    #[cfg(target_family = "wasm")]
    return Ok(device.create_buffer(desc));

    #[cfg(not(target_family = "wasm"))]
    {
        let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = device.create_buffer(desc);
        match cubecl_environment::future::block_on(scope.pop()) {
            Some(_) => Err(IoError::OutOfMemory {
                size: desc.size,
                backtrace: BackTrace::capture(),
            }),
            None => Ok(buffer),
        }
    }
}

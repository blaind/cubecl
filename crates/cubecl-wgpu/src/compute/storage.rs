use cubecl_core::server::IoError;
use cubecl_runtime::storage::{ComputeStorage, StorageHandle, StorageId, StorageUtilization};
use hashbrown::HashMap;
use std::{num::NonZeroU64, sync::Arc};
use wgpu::BufferUsages;

/// Minimum buffer size in bytes. The WebGPU spec requires buffer sizes > 0, and shaders
/// declare typed arrays (e.g. `array<vec4<f32>>`) that impose a minimum binding size.
/// 32 bytes covers the largest possible binding type (`vec4<f64>`).
const MIN_BUFFER_SIZE: u64 = 32;

/// Buffer storage for wgpu.
pub struct WgpuStorage {
    memory: HashMap<StorageId, WgpuMemory>,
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

/// The memory resource that can be allocated for wgpu.
pub struct WgpuResource {
    /// The wgpu buffer.
    pub buffer: wgpu::Buffer,
    /// The buffer device address, if supported
    pub address: Option<NonZeroU64>,
    /// The buffer offset.
    pub offset: u64,
    /// The size of the resource.
    ///
    /// # Notes
    ///
    /// The result considers the offset.
    pub size: u64,
    retention: Option<Arc<dyn WgpuResourceRetention>>,
}

/// The memory that can be allocated for wgpu.
pub struct WgpuMemory {
    /// The wgpu buffer.
    pub buffer: wgpu::Buffer,
    /// The buffer device address, if supported
    pub address: Option<NonZeroU64>,
    retention: Option<Arc<dyn WgpuResourceRetention>>,
}

/// Type-erased owner retained alongside an externally registered wgpu buffer.
///
/// Engine integrations can use this to keep a logical slot lease alive even though cloning the
/// underlying [`wgpu::Buffer`] would otherwise allow that slot to be recycled.
pub trait WgpuResourceRetention: Send + Sync {}

impl<T> WgpuResourceRetention for T where T: Send + Sync {}

impl core::fmt::Debug for WgpuResource {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("WgpuResource")
            .field("buffer", &self.buffer)
            .field("address", &self.address)
            .field("offset", &self.offset)
            .field("size", &self.size)
            .field("retained", &self.retention.is_some())
            .finish()
    }
}

impl core::fmt::Debug for WgpuMemory {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("WgpuMemory")
            .field("buffer", &self.buffer)
            .field("address", &self.address)
            .field("retained", &self.retention.is_some())
            .finish()
    }
}

impl WgpuMemory {
    fn new(buffer: wgpu::Buffer, address: Option<NonZeroU64>) -> Self {
        Self {
            buffer,
            address,
            retention: None,
        }
    }
}

impl WgpuResource {
    /// Creates a resource view without an external lifetime sidecar.
    pub fn new(buffer: wgpu::Buffer, address: Option<NonZeroU64>, offset: u64, size: u64) -> Self {
        Self {
            buffer,
            address,
            offset,
            size,
            retention: None,
        }
    }

    /// Creates a view over an externally allocated wgpu buffer.
    ///
    /// The buffer must belong to the same device as the `CubeCL` client that registers it.
    pub fn from_external_buffer(buffer: wgpu::Buffer, offset: u64, size: u64) -> Self {
        Self::new(buffer, None, offset, size)
    }

    /// Creates an external buffer view that retains its logical owner.
    ///
    /// The retention value remains alive while a managed handle or queued wgpu binding can access
    /// the buffer.
    pub fn from_external_buffer_with_retention<T>(
        buffer: wgpu::Buffer,
        offset: u64,
        size: u64,
        retention: Arc<T>,
    ) -> Self
    where
        T: Send + Sync + 'static,
    {
        Self {
            buffer,
            address: None,
            offset,
            size,
            retention: Some(retention),
        }
    }

    fn with_retention(mut self, retention: Option<Arc<dyn WgpuResourceRetention>>) -> Self {
        self.retention = retention;
        self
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
            device,
            buffer_usages: usages,
            mem_alignment,
            vk_storage,
        }
    }
}

impl ComputeStorage for WgpuStorage {
    type Resource = WgpuResource;

    fn alignment(&self) -> usize {
        self.mem_alignment
    }

    fn get(&mut self, handle: &StorageHandle) -> Self::Resource {
        let memory = self.memory.get(&handle.id).unwrap();
        WgpuResource::new(
            memory.buffer.clone(),
            memory.address,
            handle.offset(),
            handle.size(),
        )
        .with_retention(memory.retention.clone())
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip(self, size))
    )]
    fn alloc(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let id = StorageId::new();

        let alloc_size = size.max(MIN_BUFFER_SIZE);

        let memory = self.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: alloc_size,
            usage: self.buffer_usages,
            mapped_at_creation: false,
        })?;

        self.memory.insert(id, memory);
        Ok(StorageHandle::new(
            id,
            StorageUtilization { offset: 0, size },
        ))
    }

    fn register_external(&mut self, resource: Self::Resource) -> Result<StorageHandle, IoError> {
        if resource.size == 0 {
            return Err(IoError::InvalidResource {
                reason: "external wgpu resources must have a positive logical size".into(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            });
        }
        if self.mem_alignment != 0 && !resource.offset.is_multiple_of(self.mem_alignment as u64) {
            return Err(IoError::InvalidResource {
                reason: format!(
                    "external wgpu buffer offset {} is not aligned to {} bytes",
                    resource.offset, self.mem_alignment
                )
                .into(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            });
        }
        if !resource.buffer.usage().contains(BufferUsages::STORAGE) {
            return Err(IoError::InvalidResource {
                reason: "external wgpu buffers require STORAGE usage".into(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            });
        }
        let binding_size = resource
            .size
            .checked_add(3)
            .map(|size| size / 4 * 4)
            .ok_or_else(|| IoError::InvalidResource {
                reason: "external wgpu resource size overflows binding alignment".into(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            })?;
        let binding_limit = self.device.limits().max_storage_buffer_binding_size;
        if binding_size > binding_limit {
            return Err(IoError::InvalidResource {
                reason: format!(
                    "external wgpu resource binding requires {binding_size} bytes, exceeding \
                     the device limit of {binding_limit} bytes"
                )
                .into(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            });
        }
        let range_end =
            resource
                .offset
                .checked_add(binding_size)
                .ok_or_else(|| IoError::InvalidResource {
                    reason: "external wgpu resource range overflows".into(),
                    backtrace: cubecl_common::backtrace::BackTrace::capture(),
                })?;
        if range_end > resource.buffer.size() {
            return Err(IoError::InvalidResource {
                reason: format!(
                    "external wgpu resource range ends at {range_end}, beyond buffer size {}",
                    resource.buffer.size()
                )
                .into(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            });
        }

        let id = StorageId::new();
        let utilization = StorageUtilization {
            offset: resource.offset,
            size: resource.size,
        };
        self.memory.insert(
            id,
            WgpuMemory {
                buffer: resource.buffer,
                address: resource.address,
                retention: resource.retention,
            },
        );
        Ok(StorageHandle::new(id, utilization))
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip(self)))]
    fn dealloc(&mut self, id: StorageId) {
        self.memory.remove(&id);
    }

    fn flush(&mut self) {
        // We don't wait for dealloc
    }
}

impl WgpuStorage {
    #[cfg(feature = "spirv")]
    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> Result<WgpuMemory, IoError> {
        if self.vk_storage {
            // wgpu currently doesn't expose this, even though it's used internally for acceleration
            // structures. While we could use the acceleration structure input flag, that would
            // then require ray tracing to be supported. So we need to allocate manually, then import
            // the native buffer into wgpu using `from_raw_managed`.
            // This actually skips some of the buffer batching stuff we don't really want in `gpu_allocator`.
            let (buffer, addr) = crate::backend::vulkan::create_storage_buffer(&self.device, desc)?;
            Ok(WgpuMemory::new(buffer, NonZeroU64::new(addr)))
        } else {
            Ok(WgpuMemory::new(self.device.create_buffer(desc), None))
        }
    }

    #[cfg(not(feature = "spirv"))]
    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> Result<WgpuMemory, IoError> {
        Ok(WgpuMemory::new(self.device.create_buffer(desc), None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop_device() -> wgpu::Device {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::NOOP,
            backend_options: wgpu::BackendOptions {
                noop: wgpu::NoopBackendOptions {
                    enable: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = cubecl_common::future::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        )
        .unwrap();
        let (device, _queue) = cubecl_common::future::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor::default()),
        )
        .unwrap();
        device
    }

    #[test]
    fn external_registration_retains_the_original_buffer() {
        let device = noop_device();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cubecl external registration test"),
            size: 512,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut storage = WgpuStorage::new(
            256,
            device,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
            false,
        );

        let handle = storage
            .register_external(WgpuResource::from_external_buffer(buffer.clone(), 256, 128))
            .unwrap();
        let resource = storage.get(&handle);

        assert_eq!(resource.buffer, buffer);
        assert_eq!(resource.offset, 256);
        assert_eq!(resource.size, 128);
    }

    #[test]
    fn external_registration_rejects_invalid_bindings() {
        let device = noop_device();
        let missing_usage = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 512,
            usage: BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let storage_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 512,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut storage = WgpuStorage::new(256, device, BufferUsages::STORAGE, false);

        assert!(matches!(
            storage.register_external(WgpuResource::from_external_buffer(missing_usage, 0, 128)),
            Err(IoError::InvalidResource { .. })
        ));
        assert!(matches!(
            storage.register_external(WgpuResource::from_external_buffer(
                storage_buffer.clone(),
                4,
                128
            )),
            Err(IoError::InvalidResource { .. })
        ));
        assert!(matches!(
            storage.register_external(WgpuResource::from_external_buffer(storage_buffer, 256, 512)),
            Err(IoError::InvalidResource { .. })
        ));
    }

    #[test]
    fn external_retention_outlives_storage_while_a_binding_resource_exists() {
        #[derive(Debug)]
        struct Retention;

        let device = noop_device();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let retention = Arc::new(Retention);
        let retained = Arc::downgrade(&retention);
        let mut storage = WgpuStorage::new(256, device, BufferUsages::STORAGE, false);
        let handle = storage
            .register_external(WgpuResource::from_external_buffer_with_retention(
                buffer, 0, 256, retention,
            ))
            .unwrap();
        let queued_resource = storage.get(&handle);

        storage.dealloc(handle.id);
        assert!(retained.upgrade().is_some());

        drop(queued_resource);
        assert!(retained.upgrade().is_none());
    }
}

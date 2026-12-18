use super::{ManagedMemoryBinding, ManagedMemoryHandle, MemoryPool, PageMapping, Slice};
use crate::memory_management::{
    Cleanup, ErrorGraph, ExternalRelease, MemoryLocation, MemoryPoolKind, MemoryPoolReport,
    MemoryUsage, PageGuard,
};
use crate::server::IoError;
use crate::storage::{ComputeStorage, StorageHandle};
use alloc::vec::Vec;
use cubecl_environment::backtrace::BackTrace;

/// Storage allocated outside the runtime and registered with it, so kernels
/// can use it in place.
///
/// A registered slice is addressed, bound and resolved like any other, and is
/// tainted and guarded the same way. What sets the pool apart is that it owns
/// none of its memory: it never serves a reservation, never relocates a
/// slice, and once nothing holds a slice an explicit cleanup hands its
/// storage back, which forgets the resource and leaves the memory to its
/// owner. A periodic cleanup leaves it alone, so the owner gets it back at a
/// point the caller chose: a full explicit cleanup of the memory, or
/// [`MemoryManagement::release_unused_external`](crate::memory_management::MemoryManagement::release_unused_external),
/// which runs this pool's explicit cleanup alone.
pub struct ExternalPool {
    /// Each registered slice, indexed by [`MemoryLocation::slice`]. Released
    /// entries are tombstoned rather than removed, so a live handle's
    /// location keeps pointing at its own slice.
    slices: Vec<Option<Slice>>,
    /// Positions of the tombstones, reused by the next registration.
    vacant: Vec<usize>,
    location_base: MemoryLocation,
    /// The most slices ever registered at once.
    pages_peak: u64,
    /// The largest resource ever registered, in bytes.
    largest_alloc: u64,
}

impl ExternalPool {
    /// Create an empty pool whose slices carry `pool_pos`.
    pub fn new(pool_pos: u8) -> Self {
        Self {
            slices: Vec::new(),
            vacant: Vec::new(),
            location_base: MemoryLocation::new(pool_pos, 0, 0),
            pages_peak: 0,
            largest_alloc: 0,
        }
    }

    /// Track `storage`, registered with the storage beforehand, and return
    /// the handle that owns it.
    pub fn register(&mut self, storage: StorageHandle) -> ManagedMemoryHandle {
        let size = storage.size();
        let slice = Slice::new(storage, 0);

        let index = match self.vacant.pop() {
            Some(index) => index,
            None => {
                self.slices.push(None);
                self.slices.len() - 1
            }
        };
        let mut location = self.location_base;
        location.slice = index as u32;
        slice.descriptor().update_location(location);

        let handle = slice.handle.clone();
        self.slices[index] = Some(slice);
        self.pages_peak = self.pages_peak.max(self.live().count() as u64);
        self.largest_alloc = self.largest_alloc.max(size);

        handle
    }

    /// Hand every slice nothing holds back to the storage, which is what an
    /// explicit cleanup does, and count the slices handed back and the ones
    /// that stay.
    pub fn release_unused<Storage: ComputeStorage>(
        &mut self,
        storage: &mut Storage,
        failures: &mut ErrorGraph,
    ) -> ExternalRelease {
        let mut outcome = ExternalRelease::default();
        for (index, entry) in self.slices.iter_mut().enumerate() {
            let Some(slice) = entry else { continue };
            if !slice.is_free() {
                outcome.remaining += 1;
                continue;
            }
            storage.dealloc(slice.storage.id);
            slice.tainted.clear(failures);
            *entry = None;
            self.vacant.push(index);
            outcome.released += 1;
        }
        outcome
    }

    /// A structured snapshot of the pool: shape, usage, high-water marks.
    pub(crate) fn report(&self) -> MemoryPoolReport {
        MemoryPoolReport {
            kind: MemoryPoolKind::External,
            usage: self.get_memory_usage(),
            pages: self.live().count() as u64,
            pages_peak: self.pages_peak,
            pages_unmapped: 0,
            largest_alloc: self.largest_alloc,
        }
    }

    fn live(&self) -> impl Iterator<Item = &Slice> {
        self.slices.iter().flatten()
    }

    fn slice_mut(&mut self, index: usize) -> Result<&mut Slice, IoError> {
        self.slices
            .get_mut(index)
            .and_then(|slice| slice.as_mut())
            .ok_or_else(|| missing(index))
    }
}

fn missing(index: usize) -> IoError {
    IoError::NotFound {
        backtrace: BackTrace::capture(),
        reason: alloc::format!("External memory slice {index} doesn't exist").into(),
    }
}

impl MemoryPool for ExternalPool {
    fn accept(&self, _size: u64) -> bool {
        false
    }

    fn bind(
        &mut self,
        reserved: ManagedMemoryHandle,
        assigned: ManagedMemoryHandle,
        _cursor: u64,
        failures: &mut ErrorGraph,
    ) -> Result<(), IoError> {
        let slice = self.slice_mut(reserved.descriptor().slice())?;

        assigned
            .descriptor()
            .update_location(reserved.descriptor().location());
        slice.bind(assigned, failures);

        Ok(())
    }

    fn find(&self, binding: &ManagedMemoryBinding) -> Result<&Slice, IoError> {
        let index = binding.descriptor().slice();

        self.slices
            .get(index)
            .and_then(|slice| slice.as_ref())
            .ok_or_else(|| missing(index))
    }

    fn find_mut(&mut self, binding: &ManagedMemoryBinding) -> Result<&mut Slice, IoError> {
        self.slice_mut(binding.descriptor().slice())
    }

    /// Registered storage is the owner's to size: it never serves a
    /// reservation, however well it fits.
    fn try_reserve(
        &mut self,
        _size: u64,
        _failures: &mut ErrorGraph,
    ) -> Option<ManagedMemoryHandle> {
        None
    }

    fn alloc<Storage: ComputeStorage>(
        &mut self,
        _storage: &mut Storage,
        _size: u64,
        _mapping: PageMapping,
        _failures: &mut ErrorGraph,
    ) -> Result<ManagedMemoryHandle, IoError> {
        Err(IoError::UnsupportedIoOperation {
            backtrace: BackTrace::capture(),
        })
    }

    fn get_memory_usage(&self) -> MemoryUsage {
        let used: Vec<_> = self.live().filter(|slice| !slice.is_free()).collect();

        MemoryUsage {
            number_allocs: used.len() as u64,
            bytes_in_use: used.iter().map(|slice| slice.storage.size()).sum(),
            bytes_padding: 0,
            bytes_reserved: self.live().map(|slice| slice.storage.size()).sum(),
        }
    }

    fn guard(&mut self, location: MemoryLocation) -> Option<PageGuard> {
        let slice = self.slices.get(location.slice as usize)?.as_ref()?;
        Some(PageGuard::allocation(slice.handle.clone().binding()))
    }

    /// On an explicit cleanup, hand every slice nothing holds back to the
    /// storage. Periodic cleanups are ignored: the owner gets its memory back
    /// when the caller asks, not whenever a reservation passes by.
    fn cleanup<Storage: ComputeStorage>(
        &mut self,
        storage: &mut Storage,
        _alloc_nr: u64,
        cleanup: Cleanup,
        failures: &mut ErrorGraph,
    ) {
        if cleanup == Cleanup::Explicit {
            self.release_unused(storage, failures);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_management::EXTERNAL_POOL_POS;
    use crate::storage::{StorageId, StorageUtilization};
    use alloc::vec;

    #[derive(Default)]
    struct ReleaseLog {
        released: Vec<StorageId>,
    }

    impl ComputeStorage for ReleaseLog {
        type Resource = ();

        fn alignment(&self) -> usize {
            1
        }

        fn get(&mut self, _handle: &StorageHandle) -> Result<Self::Resource, IoError> {
            Ok(())
        }

        fn alloc(&mut self, _size: u64) -> Result<StorageHandle, IoError> {
            unreachable!("the external pool never allocates")
        }

        fn dealloc(&mut self, id: StorageId) {
            self.released.push(id);
        }

        fn flush(&mut self) {}

        fn bytes_allocated(&self) -> u64 {
            0
        }
    }

    fn storage(size: u64) -> StorageHandle {
        StorageHandle::new(StorageId::new(), StorageUtilization { offset: 0, size })
    }

    #[test]
    fn registered_storage_never_serves_a_reservation() {
        let mut pool = ExternalPool::new(EXTERNAL_POOL_POS);
        let mut failures = ErrorGraph::default();
        drop(pool.register(storage(64)));

        assert!(!pool.accept(64));
        assert!(pool.try_reserve(64, &mut failures).is_none());
    }

    /// The owner's data is not an output to reuse: a registration's handle never offers itself
    /// for an in-place write, alone or not, while it still lets its storage go once dropped.
    #[test]
    fn registered_storage_is_never_mutable_in_place() {
        let mut pool = ExternalPool::new(EXTERNAL_POOL_POS);
        let mut log = ReleaseLog::default();
        let mut failures = ErrorGraph::default();
        let handle = pool.register(storage(64));

        assert!(!handle.can_mut(), "held by its pool and one user");
        drop(handle);

        pool.cleanup(&mut log, 0, Cleanup::Explicit, &mut failures);
        assert_eq!(log.released.len(), 1, "released once nothing holds it");
    }

    #[test]
    fn explicit_cleanup_releases_free_storage_and_keeps_live_locations() {
        let mut pool = ExternalPool::new(EXTERNAL_POOL_POS);
        let mut log = ReleaseLog::default();
        let mut failures = ErrorGraph::default();
        let released = pool.register(storage(64));
        let released_id = pool.find(&released.clone().binding()).unwrap().storage.id;
        let retained = pool.register(storage(128));
        drop(released);

        pool.cleanup(&mut log, 0, Cleanup::Periodic, &mut failures);
        assert!(log.released.is_empty());

        pool.cleanup(&mut log, 0, Cleanup::Explicit, &mut failures);
        assert_eq!(log.released, vec![released_id]);
        assert_eq!(retained.descriptor().slice(), 1);
        let slice = pool.find(&retained.clone().binding()).unwrap();
        assert_eq!(slice.storage.size(), 128);
        assert_eq!(pool.get_memory_usage().bytes_reserved, 128);

        let reused = pool.register(storage(32));
        assert_eq!(reused.descriptor().slice(), 0);
    }
}

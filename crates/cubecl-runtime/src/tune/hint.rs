//! What a program knows about the tunables of a library.

use core::any::Any;
use cubecl_environment::sync::RwLock;

/// Rates a tunable for a key, higher for a better one, or `None` for what it knows nothing about.
///
/// The key is the [autotune key](super::AutotuneKey) of the library that built the set, and the
/// tunable its [name](super::Tunable::new) there.
pub type GuessHint = fn(key: &dyn Any, tunable: &str) -> Option<i32>;

static HINT: RwLock<Option<GuessHint>> = RwLock::new(None);

/// Help streams [without tuning](cubecl_environment::stream::StreamId::untuned) to choose between
/// tunables that the groups of their set rate the same.
///
/// A set can only say in its groups what is worth measuring, and leaves the rest to the
/// measurement. Without one its order has to decide, which knows nothing of the size of the work.
/// A program that has measured the kernels can say more. It never overrules a group, and a tuned
/// stream does not ask it.
///
/// It counts for the keys that have no guess yet, so set it before the first work.
pub fn set_guess_hint(hint: GuessHint) {
    *HINT.write() = Some(hint);
}

/// What the program says about the tunable, the lowest rating if nothing.
pub(crate) fn rating(key: &dyn Any, tunable: &str) -> i32 {
    let hint = *HINT.read();
    hint.and_then(|hint| hint(key, tunable)).unwrap_or(i32::MIN)
}

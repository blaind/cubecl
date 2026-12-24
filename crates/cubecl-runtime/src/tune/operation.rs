use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt::{Debug, Display};
use core::hash::Hash;
use cubecl_common::hash::StableHasher;
use cubecl_environment::{collections::HashMap, sync::RwLock};
use cubecl_ir::features::Plane;

use alloc::format;

use crate::{
    client::Client,
    tune::{Bounds, BoundsGenerator, Eviction, Evictor},
};

use super::{
    AutotuneError, input_generator::InputGenerator, key_generator::KeyGenerator,
    tune_inputs::TuneInputs,
};
use super::{Tunable, TunePlan, hint};

/// A type-erased delegate for a tunable function.
///
/// The lifetime `'inp` is the lifetime of the input data, the function must be defined such that
/// it can be called for any lifetime `inp` and produce a `Result<Out, AutotuneError>`.
type TuneDelegate<I, Out> =
    dyn for<'inp> Fn(<I as TuneInputs>::At<'inp>) -> Result<Out, AutotuneError> + Send + Sync;

/// A named, type-erased tunable function stored in a [`TunableSet`]. Constructed via
/// [`Tunable::new`](super::Tunable::new); callers don't name this type directly.
#[derive(new)]
pub struct TuneFn<I: TuneInputs, Out> {
    pub(crate) name: String,
    func: Box<TuneDelegate<I, Out>>,
}

impl<I: TuneInputs, Out: 'static> TuneFn<I, Out> {
    /// Run the wrapped function on the given inputs.
    pub fn execute<'a>(&self, inputs: <I as TuneInputs>::At<'a>) -> Result<Out, AutotuneError> {
        (self.func)(inputs)
    }
}

/// A set of candidate tunable functions for autotune, sharing a key generator and an
/// input generator. See [`TuneInputs`] for the `F` parameter.
///
/// `Id` is what its tunables are [identified](Tunable::identified) by, inferred from the
/// tunables it is given: `()` for tunables built by [`Tunable::new`], named and nothing more.
pub struct TunableSet<K: AutotuneKey, F: TuneInputs, Output: 'static, Id = ()> {
    tunables: Vec<Tunable<K, F, Output, Id>>,
    key_gen: Arc<dyn KeyGenerator<K, F> + Send + Sync>,
    input_gen: Arc<dyn InputGenerator<K, F> + Send + Sync>,
    bounds_gen: Option<Arc<dyn BoundsGenerator<K, F> + Send + Sync>>,
    eviction: Option<Arc<dyn Eviction<K, F> + Send + Sync>>,
    short_circuit: bool,
    /// What [`best_guess`](Self::best_guess) picked for each key.
    guesses: RwLock<HashMap<K, usize>>,
}

impl<K: AutotuneKey, F: TuneInputs, Output: 'static, Id> TunableSet<K, F, Output, Id> {
    /// Create a tunable set from a key generator and an input generator.
    pub fn new(key_gen: impl KeyGenerator<K, F>, input_gen: impl InputGenerator<K, F>) -> Self {
        Self {
            tunables: Default::default(),
            input_gen: Arc::new(input_gen),
            key_gen: Arc::new(key_gen),
            bounds_gen: None,
            eviction: None,
            short_circuit: true,
            guesses: RwLock::new(HashMap::new()),
        }
    }

    /// Shorthand for [`new`](Self::new) with a [`CloneInputGenerator`](super::CloneInputGenerator): benchmarks run
    /// on clones of the real call inputs.
    pub fn new_cloning_inputs(key_gen: impl KeyGenerator<K, F>) -> Self {
        Self::new(key_gen, super::CloneInputGenerator)
    }

    /// The number of tunables in the set.
    pub fn len(&self) -> usize {
        self.tunables.len()
    }

    /// Whether this set contains no tunables.
    pub fn is_empty(&self) -> bool {
        self.tunables.is_empty()
    }

    /// Register a tunable with this tunable set.
    pub fn with(mut self, tunable: Tunable<K, F, Output, Id>) -> Self {
        self.tunables.push(tunable);
        self
    }

    /// Sets the autotune bounds for this set.
    pub fn with_bounds(mut self, bounds: Arc<dyn BoundsGenerator<K, F> + Send + Sync>) -> Self {
        self.bounds_gen = Some(bounds);
        self
    }

    /// Sets what runs before every measured sample, so the candidates are timed reading
    /// memory rather than the cache the previous sample left warm. See [`Eviction`].
    pub fn with_eviction(mut self, eviction: Arc<dyn Eviction<K, F> + Send + Sync>) -> Self {
        self.eviction = Some(eviction);
        self
    }

    /// Set whether bounds-based short-circuiting is enabled.
    pub fn with_short_circuit(mut self, enabled: bool) -> Self {
        self.short_circuit = enabled;
        self
    }

    /// Whether short-circuiting is enabled for this set.
    pub fn is_short_circuit_enabled(&self) -> bool {
        self.short_circuit
    }

    /// All candidate operations in this set, in registration order.
    pub fn autotunables(&self) -> impl Iterator<Item = &TuneFn<F, Output>> {
        self.tunables.iter().map(|tunable| &tunable.function)
    }

    /// Returns the [autotune plan](TunePlan) for the given set.
    pub(crate) fn plan(&self, key: &K) -> TunePlan {
        TunePlan::new(key, &self.tunables)
    }

    /// Returns the operation for the given index, matching the order returned by
    /// `autotunables`. Tunables are tried in order, so index 0 should be a good default.
    pub fn fastest(&self, fastest_index: usize) -> &TuneFn<F, Output> {
        &self.tunables[fastest_index].function
    }

    /// Run the most promising tunable that accepts these inputs, without a measurement.
    ///
    /// The pick for a key is remembered, because asking the ones that decline costs time in every
    /// call. Another one follows only if inputs with the same key are declined.
    pub(crate) fn best_guess<'a>(&self, client: &Client, key: &K, inputs: F::At<'a>) -> Output
    where
        F::At<'a>: Clone,
    {
        let known = self.guesses.read().get(key).copied();
        if let Some(index) = known
            && let Ok(output) = self.fastest(index).execute(inputs.clone())
        {
            return output;
        }

        // Without planes some tunables accept inputs for a kernel that does not compile. Only
        // then this looks for them, because it waits for the compiler.
        let has_planes = client.features().plane.contains(Plane::Ops);
        for index in self.guess_order(key) {
            let refused = (!has_planes).then(|| client.refused_kernels());
            let Ok(output) = self.fastest(index).execute(inputs.clone()) else {
                continue;
            };
            if let Some(before) = refused
                && client.forgive_refused_kernels(before)
            {
                continue;
            }
            self.guesses.write().insert(key.clone(), index);
            return output;
        }
        panic!("All autotune operations failed, no viable operation found.")
    }

    /// Every tunable, the most promising one for `key` first.
    ///
    /// The groups state which tunables are worth a try for a key and how much, so that comes
    /// first, and then what the program [knows](super::set_guess_hint). What is left is the order
    /// of the set, and it is read from its end: a set begins with what works for every input,
    /// which is the fallback, and goes on to what is made for some inputs and declines the others.
    /// So the last one that accepts is the most special one.
    fn guess_order(&self, key: &K) -> Vec<usize> {
        let mut plan = self.plan(key);
        let batches = core::iter::from_fn(|| {
            let batch = plan.next();
            (!batch.is_empty()).then_some(batch.entries)
        });
        let mut order: Vec<usize> = batches
            .flat_map(|mut entries| {
                // Without a group a tunable states nothing, so it trails its batch.
                entries.sort_by_cached_key(|entry| {
                    let rating = hint::rating(key, &self.tunables[entry.index].function.name);
                    Reverse((entry.priority, rating, entry.index))
                });
                entries.into_iter().map(|entry| entry.index)
            })
            .collect();
        // What the groups rule out is still better than nothing.
        let ruled_out: Vec<usize> = (0..self.len()).filter(|it| !order.contains(it)).collect();
        order.extend(ruled_out);
        order
    }

    /// What the tunable at `index` is [identified](Tunable::identified) by. The index is one
    /// the tuner stored for this set, so it panics out of range as [`fastest`](Self::fastest)
    /// does.
    pub(crate) fn identity(&self, index: usize) -> &Id {
        self.tunables[index].identity()
    }

    /// Compute a checksum that invalidates outdated cached auto-tune results when the
    /// set of tunable names changes.
    pub fn compute_checksum(&self) -> String {
        let mut checksum = String::new();
        for tune in &self.tunables {
            checksum += &tune.function.name;
        }
        format!("{:x}", StableHasher::hash_one(&checksum))
    }

    /// Generate a key from a set of inputs
    pub fn generate_key<'a>(&self, inputs: &F::At<'a>) -> K {
        self.key_gen.generate(inputs)
    }

    /// Generate a set of test inputs from a key and reference inputs.
    pub fn generate_inputs<'a>(&self, key: &K, inputs: &F::At<'a>) -> F::At<'a> {
        self.input_gen.generate(key, inputs)
    }

    /// The eviction registered on this set, bound to `key` and the reference `inputs`, if
    /// any: what a benchmark loop runs before each of its samples.
    pub(crate) fn evictor<'i>(&self, key: &K, inputs: &F::At<'i>) -> Option<Box<Evictor<'i>>> {
        let eviction = self.eviction.clone()?;
        let key = key.clone();
        let inputs = inputs.clone();
        Some(Box::new(move || eviction.evict(&key, &inputs)))
    }

    /// The throughput bounds registered on this set, if any.
    pub fn bounds(&self, key: &K, inputs: &F::At<'_>) -> Option<Bounds> {
        self.bounds_gen.as_ref().map(|f| f.generate(key, inputs))
    }
}

#[cfg(serializable)]
/// Trait alias, serializable for the persistent cache and the autotune log
pub trait AutotuneKey:
    Clone
    + Debug
    + PartialEq
    + Eq
    + Hash
    + Display
    + serde::Serialize
    + serde::de::DeserializeOwned
    + Send
    + Sync
    + 'static
{
}
#[cfg(not(serializable))]
/// Trait alias
pub trait AutotuneKey:
    Clone + Debug + PartialEq + Eq + Hash + Display + Send + Sync + 'static
{
}

impl AutotuneKey for String {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::{OrderedSettings, TuneGroup};
    use core::any::Any;

    fn order(tunables: Vec<Tunable<String, (), ()>>) -> Vec<usize> {
        let set =
            TunableSet::<String, (), ()>::new(|_: &()| String::new(), |_: &String, _: &()| ());
        let set = tunables.into_iter().fold(set, TunableSet::with);
        set.guess_order(&String::new())
    }

    fn tunable() -> Tunable<String, (), ()> {
        Tunable::new("fake", |()| Ok::<(), String>(()))
    }

    /// A set without groups begins with its fallback.
    #[test]
    fn a_guess_without_groups_starts_at_the_end() {
        assert_eq!(
            order(alloc::vec![tunable(), tunable(), tunable()]),
            [2, 1, 0]
        );
    }

    #[test]
    fn a_guess_follows_the_groups_first() {
        let likely = TuneGroup::new("likely", |_: &String| 2);
        let unlikely = TuneGroup::new("unlikely", |_: &String| 1);
        let tunables = alloc::vec![
            tunable(),
            tunable().group(&likely, |_| 3),
            tunable().group(&likely, |_| 3),
            tunable().group(&likely, |_| 1),
            tunable().group(&unlikely, |_| 9),
            tunable().group(&likely, |_| -1),
        ];
        assert_eq!(order(tunables), [2, 1, 0, 3, 4, 5]);
    }

    /// A program that knows more decides within a batch, and never against the groups.
    #[test]
    fn a_hint_decides_between_equals() {
        fn hint(key: &dyn Any, tunable: &str) -> Option<i32> {
            let key = key.downcast_ref::<String>()?;
            (key == "known" && tunable == "good").then_some(1)
        }
        crate::tune::set_guess_hint(hint);
        let group = TuneGroup::new("group", |_: &String| 1);
        let named = |name| Tunable::<String, (), ()>::new(name, |()| Ok::<(), String>(()));
        let set =
            TunableSet::<String, (), ()>::new(|_: &()| String::new(), |_: &String, _: &()| ())
                .with(named("good"))
                .with(named("good").group(&group, |_| 1))
                .with(named("good").group(&group, |_| 2))
                .with(named("other").group(&group, |_| 2));
        assert_eq!(set.guess_order(&"known".into()), [2, 3, 0, 1]);
        assert_eq!(set.guess_order(&"unknown".into()), [3, 2, 0, 1]);
    }

    /// The members of an ordered group are all in one batch, and the best one is not the last.
    #[test]
    fn a_guess_follows_the_priorities_of_an_ordered_group() {
        let ordered = TuneGroup::ordered("ordered", |_: &String| 1, OrderedSettings::default());
        let tunables = alloc::vec![
            tunable().group(&ordered, |_| 1),
            tunable().group(&ordered, |_| 5),
            tunable().group(&ordered, |_| 5),
            tunable().group(&ordered, |_| 2),
        ];
        assert_eq!(order(tunables), [2, 1, 3, 0]);
    }
}

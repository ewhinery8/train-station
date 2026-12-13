//! Force-only pass-local node indexes; discovery and leaf accumulation stay unchanged.

use std::collections::{HashMap, hash_map};
use std::iter::FusedIterator;
use std::ops::Index;

use super::NodeWork;
#[cfg(any(test, feature = "validation"))]
use crate::consist::Consist;
#[cfg(any(test, feature = "validation"))]
use crate::gradtrack::graph::TrackParent;

pub(super) enum NodeTable {
    Map(HashMap<usize, NodeWork>),
    #[cfg(any(test, feature = "validation"))]
    Indexed(DenseNodes),
}

#[cfg(any(test, feature = "validation"))]
pub(super) struct DenseNodes {
    rows: Vec<NodeWork>,
    positions: HashMap<usize, usize>,
    parents: Vec<Consist<Option<usize>>>,
}

impl NodeTable {
    #[inline]
    pub(super) fn new(nodes: HashMap<usize, NodeWork>) -> Self {
        Self::Map(nodes)
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Map(nodes) => nodes.len(),
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(nodes) => nodes.rows.len(),
        }
    }

    #[inline]
    pub(super) fn root_key(&self, pointer: usize) -> usize {
        match self {
            Self::Map(_) => pointer,
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(nodes) => nodes.positions[&pointer],
        }
    }

    #[inline]
    pub(super) fn parent_key(&self, node: usize, edge: usize) -> Option<usize> {
        match self {
            Self::Map(_) => {
                let _ = (node, edge);
                None
            }
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(nodes) => nodes.parents[node].as_ref()[edge],
        }
    }

    #[inline]
    pub(super) fn get_mut(&mut self, key: &usize) -> Option<&mut NodeWork> {
        match self {
            Self::Map(nodes) => nodes.get_mut(key),
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(nodes) => nodes.rows.get_mut(*key),
        }
    }

    #[inline]
    pub(super) fn iter(&self) -> Iter<'_> {
        match self {
            Self::Map(nodes) => Iter::Map(nodes.iter()),
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(nodes) => Iter::Indexed(nodes.rows.iter().enumerate()),
        }
    }

    #[inline]
    pub(super) fn values(&self) -> impl ExactSizeIterator<Item = &NodeWork> + FusedIterator {
        self.iter().map(|(_, work)| work)
    }

    #[cfg(any(test, feature = "validation"))]
    pub(super) fn index_if_enabled(&mut self, order: &mut Option<Vec<usize>>) {
        if !ENABLED.with(std::cell::Cell::get) {
            return;
        }
        let Self::Map(nodes) = self else {
            return;
        };

        let mut positions = HashMap::with_capacity(nodes.len());
        let mut rows = Vec::with_capacity(nodes.len());

        // HashMap's current traversal is retained for readiness and publication.
        for (pointer, work) in std::mem::take(nodes) {
            positions.insert(pointer, rows.len());
            rows.push(work);
        }

        let parents = rows
            .iter()
            .map(|work| {
                work.node
                    .edges()
                    .iter()
                    .map(|edge| match edge.parent() {
                        TrackParent::Node { node, .. } => Some(positions[&super::ptr_key(&**node)]),
                        TrackParent::Leaf(_) => None,
                    })
                    .collect()
            })
            .collect();

        if let Some(order) = order {
            for key in order {
                *key = positions[key];
            }
        }

        *self = Self::Indexed(DenseNodes {
            rows,
            positions,
            parents,
        });
    }
}

impl Index<&usize> for NodeTable {
    type Output = NodeWork;

    #[inline]
    fn index(&self, key: &usize) -> &Self::Output {
        match self {
            Self::Map(nodes) => &nodes[key],
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(nodes) => &nodes.rows[*key],
        }
    }
}

pub(super) enum Iter<'a> {
    Map(hash_map::Iter<'a, usize, NodeWork>),
    #[cfg(any(test, feature = "validation"))]
    Indexed(std::iter::Enumerate<std::slice::Iter<'a, NodeWork>>),
}

impl<'a> Iterator for Iter<'a> {
    type Item = (usize, &'a NodeWork);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Map(iter) => iter.next().map(|(&key, work)| (key, work)),
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let count = self.len();
        (count, Some(count))
    }
}

impl ExactSizeIterator for Iter<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Map(iter) => iter.len(),
            #[cfg(any(test, feature = "validation"))]
            Self::Indexed(iter) => iter.len(),
        }
    }
}

impl FusedIterator for Iter<'_> {}

impl<'a> IntoIterator for &'a NodeTable {
    type Item = (usize, &'a NodeWork);
    type IntoIter = Iter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(any(test, feature = "validation"))]
thread_local! {
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "validation"))]
pub(crate) fn with_indexed_nodes<T>(body: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENABLED.with(|enabled| enabled.set(self.0));
        }
    }
    let _restore = Restore(ENABLED.with(|enabled| enabled.replace(true)));
    body()
}

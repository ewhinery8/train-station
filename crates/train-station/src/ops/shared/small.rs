//! Fixed-length scratch that stays in the frame up to `N` items.

/// `len` copies of one value. Above `N` items the buffer spills to the heap.
///
/// Used for per-call axis lists, shapes, strides and odometer counters, so a
/// call at ordinary rank allocates nothing.
#[derive(Clone)]
pub(crate) enum Small<T: Copy, const N: usize> {
    Inline { len: usize, items: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> Small<T, N> {
    #[inline]
    pub(crate) const fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(items) => items.len(),
        }
    }

    #[inline]
    pub(crate) fn filled(len: usize, value: T) -> Self {
        if len <= N {
            Self::Inline {
                len,
                items: [value; N],
            }
        } else {
            Self::Heap(vec![value; len])
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, items } => &items[..*len],
            Self::Heap(items) => items,
        }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { len, items } => &mut items[..*len],
            Self::Heap(items) => items,
        }
    }
}

impl<T: Copy, const N: usize> AsRef<[T]> for Small<T, N> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> AsMut<[T]> for Small<T, N> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + std::fmt::Debug, const N: usize> std::fmt::Debug for Small<T, N> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_slice(), formatter)
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for Small<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const N: usize> Eq for Small<T, N> {}
impl<T: Copy + std::hash::Hash, const N: usize> std::hash::Hash for Small<T, N> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(self.as_slice(), state);
    }
}

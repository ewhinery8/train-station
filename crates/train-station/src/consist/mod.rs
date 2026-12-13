//! Short invocation lists keep their elements inline; unusual arities spill.

use std::rc::Rc;

/// Short inline input list. Consist: up to four cars coupled for one move, then a
/// `DoubleOver` heap spill.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Consist<T> {
    Empty,
    One([T; 1]),
    Two([T; 2]),
    Three([T; 3]),
    Four([T; 4]),
    /// Heap spill when the list does not fit the inline variants. DoubleOver: more elements than
    /// the inline variants hold.
    DoubleOver(Vec<T>),
}

impl<T> Consist<T> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.as_ref().len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.as_ref().is_empty()
    }

    /// Consume a `Vec` without allocating a second buffer for arity zero through four.
    pub(crate) fn from_vec(mut values: Vec<T>) -> Self {
        match values.len() {
            0 => Self::Empty,
            1 => Self::One([values.pop().expect("len 1")]),
            2 => {
                let second = values.pop().expect("len 2");
                let first = values.pop().expect("len 2");
                Self::Two([first, second])
            }
            3 => Self::Three(values.try_into().ok().expect("len 3")),
            4 => Self::Four(values.try_into().ok().expect("len 4")),
            _ => Self::DoubleOver(values),
        }
    }

    /// Collects inside the caller's frame, so each element is written where the list
    /// lives rather than moved through an out-of-line collect. Large elements on a
    /// per-call path use this; `collect` shares the body out of line.
    #[inline(always)]
    pub(crate) fn gather(values: impl IntoIterator<Item = T>) -> Self {
        let mut values = values.into_iter();
        let Some(first) = values.next() else {
            return Self::Empty;
        };
        let Some(second) = values.next() else {
            return Self::One([first]);
        };
        let Some(third) = values.next() else {
            return Self::Two([first, second]);
        };
        let Some(fourth) = values.next() else {
            return Self::Three([first, second, third]);
        };
        let Some(fifth) = values.next() else {
            return Self::Four([first, second, third, fourth]);
        };

        Self::spill([first, second, third, fourth, fifth], values)
    }

    #[cold]
    #[inline(never)]
    fn spill(head: [T; 5], rest: impl Iterator<Item = T>) -> Self {
        let mut values = Vec::with_capacity(5 + rest.size_hint().0);
        values.extend(head);
        values.extend(rest);

        Self::DoubleOver(values)
    }

    /// One shared slice, including a reference-count header for an empty slice.
    pub(crate) fn into_rc_slice(self) -> Rc<[T]> {
        match self {
            Self::Empty => Rc::from([]),
            Self::One(values) => Rc::from(values),
            Self::Two(values) => Rc::from(values),
            Self::Three(values) => Rc::from(values),
            Self::Four(values) => Rc::from(values),
            Self::DoubleOver(values) => Rc::from(values),
        }
    }
}

impl<T> From<Vec<T>> for Consist<T> {
    #[inline]
    fn from(values: Vec<T>) -> Self {
        Self::from_vec(values)
    }
}

impl<T> AsRef<[T]> for Consist<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        match self {
            Self::Empty => &[],
            Self::One(values) => values,
            Self::Two(values) => values,
            Self::Three(values) => values,
            Self::Four(values) => values,
            Self::DoubleOver(values) => values,
        }
    }
}

impl<T> AsMut<[T]> for Consist<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        match self {
            Self::Empty => &mut [],
            Self::One(values) => values,
            Self::Two(values) => values,
            Self::Three(values) => values,
            Self::Four(values) => values,
            Self::DoubleOver(values) => values,
        }
    }
}

impl<T> FromIterator<T> for Consist<T> {
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        Self::gather(values)
    }
}

/// Iterator over a [`Consist`]. ConsistIter: walk the coupled cars in order.
pub(crate) enum ConsistIter<T> {
    Empty,
    One(std::array::IntoIter<T, 1>),
    Two(std::array::IntoIter<T, 2>),
    Three(std::array::IntoIter<T, 3>),
    Four(std::array::IntoIter<T, 4>),
    Heap(std::vec::IntoIter<T>),
}

impl<T> Iterator for ConsistIter<T> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        match self {
            Self::Empty => None,
            Self::One(values) => values.next(),
            Self::Two(values) => values.next(),
            Self::Three(values) => values.next(),
            Self::Four(values) => values.next(),
            Self::Heap(values) => values.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len(), Some(self.len()))
    }
}

impl<T> ExactSizeIterator for ConsistIter<T> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(values) => values.len(),
            Self::Two(values) => values.len(),
            Self::Three(values) => values.len(),
            Self::Four(values) => values.len(),
            Self::Heap(values) => values.len(),
        }
    }
}

impl<T> std::iter::FusedIterator for ConsistIter<T> {}
impl<T> IntoIterator for Consist<T> {
    type Item = T;
    type IntoIter = ConsistIter<T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => ConsistIter::Empty,
            Self::One(values) => ConsistIter::One(values.into_iter()),
            Self::Two(values) => ConsistIter::Two(values.into_iter()),
            Self::Three(values) => ConsistIter::Three(values.into_iter()),
            Self::Four(values) => ConsistIter::Four(values.into_iter()),
            Self::DoubleOver(values) => ConsistIter::Heap(values.into_iter()),
        }
    }
}

#[cfg(test)]
mod tests;

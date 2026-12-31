//! Tracks which parts of a buffer hold triangle pages, and how to join the gaps between them.
use std::collections::{BTreeMap, BTreeSet};

/// A page to copy to a lower place in the same buffer. Offsets and sizes are in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Move {
    pub page: usize,
    pub from: u64,
    pub to: u64,
    pub bytes: u64,
}

/// What moving pages should achieve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Goal {
    /// One gap of at least this many bytes, anywhere.
    Gap(u64),
    /// No gaps before the last page, so that the end of the buffer isn't needed.
    Pack,
}

/// The pages in one buffer. Nothing overlaps, and the first bytes stay reserved.
pub(super) struct Space {
    reserved: u64,
    size: u64,
    used: u64,
    /// Page and size at each offset.
    pages: BTreeMap<u64, (usize, u64)>,
    /// Length and offset of each gap.
    gaps: BTreeSet<(u64, u64)>,
}

impl Space {
    /// An empty buffer of `size` bytes that never places a page in the first `reserved` ones.
    pub fn new(reserved: u64, size: u64) -> Self {
        let mut own = Self {
            reserved,
            size,
            used: reserved,
            pages: BTreeMap::new(),
            gaps: BTreeSet::new(),
        };
        own.open(reserved, size);
        own
    }

    #[cfg(test)]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Bytes in pages, including the reserved ones.
    pub fn used(&self) -> u64 {
        self.used
    }

    /// The end of the last page.
    pub fn end(&self) -> u64 {
        let last = self.pages.last_key_value();
        last.map_or(self.reserved, |(at, (_, bytes))| at + bytes)
    }

    /// Changes the size of the buffer. Panics if a page would no longer fit.
    pub fn resize(&mut self, size: u64) {
        let end = self.end();
        assert!(end <= size, "a page is outside the new buffer");
        self.gaps.remove(&(self.size - end, end));
        self.size = size;
        self.open(end, size);
    }

    /// Places a page in the smallest gap that fits and returns its offset. Returns `None` if
    /// there is no such gap.
    pub fn place(&mut self, page: usize, bytes: u64) -> Option<u64> {
        let &(length, at) = self.gaps.range((bytes, 0)..).next()?;
        self.gaps.remove(&(length, at));
        self.open(at + bytes, at + length);
        self.pages.insert(at, (page, bytes));
        self.used += bytes;
        Some(at)
    }

    /// Frees the page at this offset. Panics if there is none.
    pub fn remove(&mut self, at: u64) {
        let (_, bytes) = self.pages.remove(&at).expect("a page starts here");
        self.used -= bytes;

        // Join the gaps on both sides.
        let before = self.pages.range(..at).next_back();
        let start = before.map_or(self.reserved, |(at, (_, bytes))| at + bytes);
        let end = self
            .pages
            .range(at..)
            .next()
            .map_or(self.size, |(&at, _)| at);
        self.gaps.remove(&(at - start, start));
        self.gaps.remove(&(end - at - bytes, at + bytes));
        self.open(start, end);
    }

    /// Moves pages down to work towards a goal. Picks the pages that need the least copying in
    /// total, and moves them for as long as `allow` returns true for their size.
    ///
    /// Call this again to continue. Returns the moves in order. Each page lands right behind the
    /// one before. Returns nothing once the goal is reached, or if there isn't enough free space
    /// in total.
    pub fn slide(&mut self, goal: Goal, mut allow: impl FnMut(u64) -> bool) -> Vec<Move> {
        // List every page with the gap before it. The last entry is the gap at the end.
        let mut end = self.reserved;
        let mut rows = Vec::with_capacity(self.pages.len() + 1);
        for (&at, &(page, bytes)) in &self.pages {
            rows.push((at - end, at, page, bytes));
            end = at + bytes;
        }
        rows.push((self.size - end, self.size, usize::MAX, 0));

        let range = match goal {
            Goal::Gap(needed) => cheapest(&rows, needed),
            Goal::Pack => {
                let first = rows.iter().position(|row| row.0 > 0);
                first.map(|first| (first, rows.len() - 1))
            }
        };
        let Some((first, last)) = range else {
            return vec![];
        };

        // Close the gaps from the front, which opens one large gap behind the moved pages.
        let mut to = rows[first].1 - rows[first].0;
        let mut moves = vec![];
        for &(_, from, page, bytes) in &rows[first..last] {
            if !allow(bytes) {
                break;
            }
            moves.push(Move {
                page,
                from,
                to,
                bytes,
            });
            to += bytes;
        }
        for own in &moves {
            self.remove(own.from);
        }
        for own in &moves {
            self.occupy(own);
        }
        moves
    }

    /// Puts a page at the start of a gap.
    fn occupy(&mut self, own: &Move) {
        let end = self.pages.range(own.to..).next();
        let end = end.map_or(self.size, |(&at, _)| at);
        let found = self.gaps.remove(&(end - own.to, own.to));
        debug_assert!(found, "the page doesn't start in a gap");
        self.open(own.to + own.bytes, end);
        self.pages.insert(own.to, (own.page, own.bytes));
        self.used += own.bytes;
    }

    fn open(&mut self, start: u64, end: u64) {
        if end > start {
            self.gaps.insert((end - start, start));
        }
    }
}

/// Finds neighbouring gaps that are large enough together, with the fewest bytes between them.
/// Pass each page's gap before it, offset, number and size. Returns the first and the last row.
fn cheapest(rows: &[(u64, u64, usize, u64)], needed: u64) -> Option<(usize, usize)> {
    let (mut first, mut free, mut between) = (0, 0, 0);
    let mut best: Option<(u64, usize, usize)> = None;
    for last in 0..rows.len() {
        free += rows[last].0;
        while first < last && free - rows[first].0 >= needed {
            free -= rows[first].0;
            between -= rows[first].3;
            first += 1;
        }
        if free >= needed && best.is_none_or(|(least, ..)| between < least) {
            best = Some((between, first, last));
        }
        between += rows[last].3;
    }
    best.map(|(_, first, last)| (first, last))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks the gaps against the pages.
    fn check(space: &Space) {
        let (mut end, mut used) = (space.reserved, space.reserved);
        let mut gaps = BTreeSet::new();
        for (&at, &(_, bytes)) in &space.pages {
            assert!(at >= end, "pages overlap");
            if at > end {
                gaps.insert((at - end, end));
            }
            end = at + bytes;
            used += bytes;
        }
        assert!(end <= space.size);
        if space.size > end {
            gaps.insert((space.size - end, end));
        }
        assert_eq!((&space.gaps, space.used), (&gaps, used));
    }

    #[test]
    fn pages_go_into_the_smallest_gap_that_fits() {
        // [reserved 8][free 20][live 28][free 8][live 12][free 4]
        let mut space = Space::new(8, 80);
        for (page, bytes) in [(0, 20), (1, 28), (2, 8), (3, 12)] {
            space.place(page, bytes).unwrap();
        }
        space.remove(8);
        space.remove(56);
        check(&space);
        assert_eq!(space.place(4, 24), None);
        assert_eq!(space.place(4, 16), Some(8));
        assert_eq!(space.place(5, 8), Some(56));
        assert_eq!(space.place(6, 8), None);
        assert_eq!(space.place(6, 4), Some(24));
        assert_eq!(space.place(7, 4), Some(76));
        assert_eq!(space.used(), space.size());
        check(&space);
    }

    #[test]
    fn a_page_that_fits_no_gap_moves_only_the_cheapest_neighbours() {
        // Every second page is gone, so half of the space is free in gaps of 8 bytes.
        let mut space = Space::new(4, 164);
        for page in 0..20 {
            space.place(page, 8).unwrap();
        }
        for page in (0..20).step_by(2) {
            space.remove(4 + 8 * page);
        }
        assert_eq!(space.place(20, 12), None);
        let moves = space.slide(Goal::Gap(12), |_| true);
        assert_eq!(moves.len(), 1);
        check(&space);
        assert_eq!(space.place(20, 12), Some(moves[0].to + 8));
        check(&space);
    }

    #[test]
    fn sliding_in_small_steps_moves_no_page_twice() {
        let mut space = Space::new(0, 1000);
        for page in 0..100 {
            space.place(page, 10).unwrap();
        }
        for page in (0..100).step_by(2) {
            space.remove(10 * page);
        }
        // Every page has a gap before it, so all of them need to move.
        let mut moved = BTreeSet::new();
        for _ in 0..25 {
            let mut left = 2;
            let moves = space.slide(Goal::Pack, |_| {
                left -= 1;
                left >= 0
            });
            assert_eq!(moves.len(), 2);
            for own in moves {
                assert!(own.to < own.from && moved.insert(own.page));
            }
            check(&space);
        }
        assert_eq!(space.end(), 500);
        for goal in [Goal::Pack, Goal::Gap(500), Goal::Gap(501)] {
            assert!(space.slide(goal, |_| true).is_empty());
        }
        space.resize(600);
        check(&space);
        assert_eq!(space.place(100, 100), Some(500));
        check(&space);
    }

    #[test]
    fn random_changes_never_lose_or_overlap_a_page() {
        let mut state = 7u64;
        let mut random = |most: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % most
        };
        let mut space = Space::new(16, 4096);
        let mut places = BTreeMap::new();
        for page in 0..20_000 {
            let bytes = 4 * (1 + random(60));
            if random(2) == 0 && !places.is_empty() {
                let index = random(places.len() as u64) as usize;
                let (&old, &(at, _)) = places.iter().nth(index).unwrap();
                places.remove(&old);
                space.remove(at);
            } else if let Some(at) = space.place(page, bytes) {
                places.insert(page, (at, bytes));
            } else if space.size() - space.used() >= bytes {
                // Enough free space in total always leads to a gap that fits.
                let mut tries = 0;
                let at = loop {
                    let mut first = true;
                    let one = |_| std::mem::take(&mut first);
                    for own in space.slide(Goal::Gap(bytes), one) {
                        let old = places.insert(own.page, (own.to, own.bytes));
                        assert_eq!(old, Some((own.from, own.bytes)));
                    }
                    if let Some(at) = space.place(page, bytes) {
                        break at;
                    }
                    tries += 1;
                    assert!(tries <= places.len());
                };
                places.insert(page, (at, bytes));
            }
            check(&space);
            let listed = space
                .pages
                .iter()
                .map(|(&at, &(page, bytes))| (page, (at, bytes)));
            assert_eq!(listed.collect::<BTreeMap<_, _>>(), places);
        }
    }
}

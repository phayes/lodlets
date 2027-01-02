//! Finds room for triangle pages in a buffer and plans which pages to move when free space is
//! split across several gaps.
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Copy `bytes` bytes of `page` from byte offset `from` to the lower offset `to` in the same
/// buffer. The ranges may overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Move {
    pub page: usize,
    pub from: u64,
    pub to: u64,
    pub bytes: u64,
}

/// The free space to create by moving pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Goal {
    /// Make one continuous block of at least this many free bytes anywhere in the buffer.
    Gap(u64),
    /// Move all free space to the end so the buffer can shrink.
    Pack,
}

/// Tracks page locations and free ranges in bytes. Pages cannot overlap each other or the
/// directory at the start of the buffer.
pub(super) struct Space {
    /// Bytes set aside at the start for the directory.
    reserved: u64,
    /// Total capacity in bytes.
    size: u64,
    /// Bytes occupied by the directory and pages.
    used: u64,
    /// Maps each starting byte offset to the page index and length in bytes.
    pages: BTreeMap<u64, (usize, u64)>,
    /// Free ranges sorted by length, then by starting offset.
    gaps: BTreeSet<(u64, u64)>,
    /// Previous byte offsets of removed pages. Moving pages clears this history.
    homes: HashMap<usize, u64>,
}

impl Space {
    /// Starts with `size` bytes and reserves the first `reserved` bytes for the directory. Pass
    /// `reserved <= size`.
    pub fn new(reserved: u64, size: u64) -> Self {
        let mut own = Self {
            reserved,
            size,
            used: reserved,
            pages: BTreeMap::new(),
            gaps: BTreeSet::new(),
            homes: HashMap::new(),
        };
        own.open(reserved, size);
        own
    }

    /// Returns the total buffer size in bytes, including the directory.
    #[cfg(test)]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Returns the combined size of the directory and all pages in bytes, excluding gaps.
    pub fn used(&self) -> u64 {
        self.used
    }

    /// Returns the byte offset just past the last page, or the directory size if no pages
    /// remain.
    pub fn end(&self) -> u64 {
        let last = self.pages.last_key_value();
        last.map_or(self.reserved, |(at, (_, bytes))| at + bytes)
    }

    /// Changes the capacity in bytes without moving pages. Panics if `size` cuts into the
    /// directory or a page.
    pub fn resize(&mut self, size: u64) {
        let end = self.end();
        assert!(end <= size, "a page is outside the new buffer");
        self.gaps.remove(&(self.size - end, end));
        self.size = size;
        self.open(end, size);
    }

    /// Reserves a nonempty page and returns its byte offset. Reuses the previous location if free,
    /// otherwise picks the smallest gap that fits. Returns `None` if no gap is large enough.
    pub fn place(&mut self, page: usize, bytes: u64) -> Option<u64> {
        let home = self.homes.remove(&page).and_then(|at| {
            let (start, end) = self.around(at);
            (start <= at && at + bytes <= end).then_some((start, end, at))
        });
        let smallest = || {
            let &(length, at) = self.gaps.range((bytes, 0)..).next()?;
            Some((at, at + length, at))
        };
        let (start, end, at) = home.or_else(smallest)?;

        // A returning page can leave free space on both sides.
        self.gaps.remove(&(end - start, start));
        self.open(start, at);
        self.open(at + bytes, end);
        self.pages.insert(at, (page, bytes));
        self.used += bytes;
        Some(at)
    }

    /// Frees the page starting at byte offset `at`. Panics if no page starts there.
    pub fn remove(&mut self, at: u64) {
        let (page, bytes) = self.pages.remove(&at).expect("a page starts here");
        self.used -= bytes;
        self.homes.insert(page, at);

        // Combine the freed range with any free space immediately before or after it.
        let (start, end) = self.around(at);
        self.gaps.remove(&(at - start, start));
        self.gaps.remove(&(end - at - bytes, at + bytes));
        self.open(start, end);
    }

    /// Returns the previous page's end and the next page's start around byte offset `at`. A page
    /// starting at `at` counts as the next page. The previous page may extend past `at`.
    fn around(&self, at: u64) -> (u64, u64) {
        let before = self.pages.range(..at).next_back();
        let after = self.pages.range(at..).next();
        (
            before.map_or(self.reserved, |(at, (_, bytes))| at + bytes),
            after.map_or(self.size, |(&at, _)| at),
        )
    }

    /// Updates the layout and returns the copies needed to put it into effect. For a requested
    /// gap, chooses the neighbouring gaps that require copying the fewest bytes.
    ///
    /// `allow` receives each page size in bytes. The first `false` stops this step. Copy the
    /// returned pages in order to consecutive destinations, then call again to continue. An
    /// empty list can mean the goal is met, total space is insufficient or the first move was
    /// refused.
    pub fn slide(&mut self, goal: Goal, mut allow: impl FnMut(u64) -> bool) -> Vec<Move> {
        // Pair each page with the gap before it. A final row accounts for unused space after
        // the last page.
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

        // Place the pages side by side so their gaps merge after the last moved page.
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
        // Reusing old offsets could split the gap just created.
        if !moves.is_empty() {
            self.homes.clear();
        }
        moves
    }

    /// Records a moved page at the start of a gap. The entire page must fit there.
    fn occupy(&mut self, own: &Move) {
        let end = self.pages.range(own.to..).next();
        let end = end.map_or(self.size, |(&at, _)| at);
        let found = self.gaps.remove(&(end - own.to, own.to));
        debug_assert!(found, "the page doesn't start in a gap");
        self.open(own.to + own.bytes, end);
        self.pages.insert(own.to, (own.page, own.bytes));
        self.used += own.bytes;
    }

    /// Records the free byte range `start..end` if it has positive length.
    fn open(&mut self, start: u64, end: u64) {
        if end > start {
            self.gaps.insert((end - start, start));
        }
    }
}

/// Finds enough consecutive gaps to free `needed` bytes with the least copying. Each row holds
/// the preceding gap size, page offset, page index and page size. Include a final row for
/// trailing space. Returns the first and last gap indices, or `None` if space is insufficient.
/// The pages to move are in `first..last`.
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

    /// Rebuilds the free ranges and byte count from the pages and checks that no pages overlap.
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
        // After removal, the 20, 8 and 4 free bytes are in separate gaps.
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

    /// Removed pages can return in any order without moving other pages, even at full capacity.
    #[test]
    fn pages_that_come_back_get_their_old_places() {
        let mut space = Space::new(4, 60);
        let sizes = [8, 24, 4, 20];
        let places = [0, 1, 2, 3].map(|page| space.place(page, sizes[page]).unwrap());
        for order in [[3, 2, 1, 0], [2, 0, 3, 1], [0, 2, 1, 3]] {
            for page in [1, 3, 0, 2] {
                space.remove(places[page]);
                check(&space);
            }
            for page in order {
                assert_eq!(space.place(page, sizes[page]), Some(places[page]));
                check(&space);
            }
        }

        // If another page takes the old location, use a different gap.
        space.remove(places[0]);
        space.remove(places[1]);
        assert_eq!(space.place(4, 10), Some(4));
        assert_eq!(space.place(0, 8), Some(14));
        assert_eq!(space.place(1, 24), None);
        check(&space);
    }

    #[test]
    fn a_page_that_fits_no_gap_moves_only_the_cheapest_neighbours() {
        // Removing alternate pages leaves five 8-byte gaps around pages of 24, 16, 4 and 12 bytes.
        let gaps = || {
            let mut space = Space::new(4, 100);
            let sizes = [8, 24, 8, 16, 8, 4, 8, 12, 8];
            let places = sizes.iter().zip(0..);
            let places = places.map(|(&bytes, page)| space.place(page, bytes).unwrap());
            let places: Vec<_> = places.collect();
            for &at in places.iter().step_by(2) {
                space.remove(at);
            }
            check(&space);
            space
        };
        let moved = |page, from, to, bytes| Move {
            page,
            from,
            to,
            bytes,
        };

        // Moving the 4-byte page is the cheapest way to join two gaps for a 12-byte page.
        let mut space = gaps();
        assert_eq!(space.place(9, 12), None);
        let moves = space.slide(Goal::Gap(12), |_| true);
        assert_eq!(moves, [moved(5, 68, 60, 4)]);
        check(&space);
        assert_eq!(space.place(9, 12), Some(64));
        check(&space);

        // A 20-byte page needs three gaps. Moving the 4-byte and 12-byte pages costs the least.
        let mut space = gaps();
        let moves = space.slide(Goal::Gap(20), |_| true);
        assert_eq!(moves, [moved(5, 68, 60, 4), moved(7, 80, 64, 12)]);
        check(&space);
        assert_eq!(space.place(9, 20), Some(76));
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
        // Each remaining page follows a gap, so packing must move every page exactly once.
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
        // Together, these pages need about twice the space, so they come and go many times.
        let sizes = [(); 64].map(|_| 4 * (1 + random(60)));
        let mut space = Space::new(16, 4096);
        let mut places = BTreeMap::new();
        let mut homes = BTreeMap::new();
        let (mut returned, mut moved, mut resized) = (0, 0, 0);
        for _ in 0..20_000 {
            if random(20) == 0 {
                let size = (2048 + 4 * random(1024)).max(space.end());
                space.resize(size);
                resized += 1;
                check(&space);
            }
            let page = random(64) as usize;
            let bytes = sizes[page];
            if let Some((at, _)) = places.remove(&page) {
                space.remove(at);
                homes.insert(page, at);
                check(&space);
                continue;
            }

            // A page that comes back must get its old place if nothing is in the way.
            let home = homes.remove(&page).filter(|&home| {
                let mut others = places.values();
                home + bytes <= space.size()
                    && others.all(|&(at, other)| at + other <= home || home + bytes <= at)
            });
            if let Some(at) = space.place(page, bytes) {
                if let Some(home) = home {
                    assert_eq!(at, home);
                    returned += 1;
                }
                places.insert(page, (at, bytes));
            } else if space.size() - space.used() >= bytes {
                assert_eq!(home, None);
                // Even moving one page per step must eventually join enough gaps for this page.
                let mut tries = 0;
                let at = loop {
                    let mut first = true;
                    let one = |_| std::mem::take(&mut first);
                    for own in space.slide(Goal::Gap(bytes), one) {
                        let old = places.insert(own.page, (own.to, own.bytes));
                        assert_eq!(old, Some((own.from, own.bytes)));
                        // Moves make the space forget all old places.
                        homes.clear();
                        moved += 1;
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
        assert!(
            returned > 500 && moved > 500 && resized > 500,
            "{returned} returned, {moved} moved, {resized} resized"
        );
    }
}

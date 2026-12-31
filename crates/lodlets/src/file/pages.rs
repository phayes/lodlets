//! Independent groups of meshlets with a sorted palette of the vertices they use.
use super::*;
use crate::voxels::Error;
use meshoptimizer_rs::{Workspace, codec::decode_meshlet_into};
use std::{fmt, ops::Range};

/// Default target in bytes of unpacked drawing data. A group is never split.
pub const PAGE_BYTES: usize = 128 << 10;
/// Number of words per virtual block of vertex rows. See `layout/fetch.wesl`.
pub const VERTEX_BLOCK: u32 = 8192;
const FLAT: u32 = 1 << 31;

fn next_block(start: u32, count: usize, stride: usize) -> Result<u32> {
    let end = start as u64 + (count * stride) as u64;
    ensure!(
        end <= u64::from(FLAT),
        "a mesh has more than 8 GiB of vertex rows"
    );
    Ok((end as u32).next_multiple_of(VERTEX_BLOCK))
}

#[derive(Clone, Debug, PartialEq)]
struct Span {
    base: u32,
    end: u32,
    parents: Vec<usize>,
}

fn visit(
    graph: &[Span],
    roots: impl IntoIterator<Item = usize>,
    result: &mut std::collections::HashSet<usize>,
) {
    result.clear();
    let mut stack = Vec::from_iter(roots);
    while let Some(id) = stack.pop() {
        if result.insert(id) {
            stack.extend(graph[id].parents.iter().copied());
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrianglePage {
    /// Index in `ModelLayout::lods`.
    pub lod: usize,
    /// Consecutive whole groups, numbered within this LOD.
    pub groups: Range<usize>,
    /// Consecutive meshlets in those groups.
    pub meshlets: Range<usize>,
    /// Pages with no coarser replacement must be available at startup.
    pub pinned: bool,
    /// Indices of coarser pages required before this page can be drawn.
    pub parents: Vec<usize>,
    pub format: VertexFormat,
    pub colored: bool,
    /// First virtual word address of this page's vertex rows within the model.
    pub vertex_base: u32,
    lod_base: u32,
    links: usize,
    graph: Arc<[Span]>,
    graph_start: usize,
    palette: Palette,
    totals: [u32; 2],
    table: Arc<[EncodedMeshlet]>,
    lists: usize,
    triangles: usize,
    words: usize,
    data: Data,
}

#[derive(Clone)]
enum Data {
    Resident(Arc<[u32]>),
    File(Arc<dyn RangeSource>, Section),
}
impl PartialEq for Data {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Resident(a), Self::Resident(b)) => a == b,
            (Self::File(_, a), Self::File(_, b)) => a == b,
            _ => false,
        }
    }
}
impl fmt::Debug for Data {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::File(_, section) => section.fmt(f),
            Self::Resident(words) => f.debug_tuple("Resident").field(&words.len()).finish(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Palette {
    count: usize,
    grown: usize,
}

/// A single allocation for the shader. Lists contain virtual vertex addresses. Triangles follow, then packed rows with inline colours.
#[derive(Clone, Debug, PartialEq)]
pub struct TriangleData {
    pub words: Vec<u32>,
    /// First triangle word, relative to the start of the allocation.
    pub first_triangle: u32,
}

impl TrianglePage {
    pub fn vertex_count(&self) -> usize {
        self.palette.count
    }
    /// Rows reused from coarser pages that must already be resident.
    pub fn shared_vertices(&self) -> usize {
        self.links
    }
    /// First vertex row relative to the start of this page.
    pub fn first_vertex(&self) -> u32 {
        (self.lists + self.triangles) as u32
    }
    /// Range of slots in the shader's virtual block table.
    pub fn blocks(&self) -> Range<u32> {
        let first = self.vertex_base / VERTEX_BLOCK;
        first..first + (self.palette.count * self.stride()).div_ceil(VERTEX_BLOCK as usize) as u32
    }
    pub fn first_triangle(&self) -> u32 {
        self.lists as u32
    }
    pub fn gpu_bytes(&self) -> u64 {
        4 * (self.lists + self.triangles + self.palette.count * self.stride()) as u64
    }
    pub fn unread(&self) -> u64 {
        match self.data {
            Data::Resident(_) => 0,
            Data::File(_, s) => s.stored,
        }
    }
    fn stride(&self) -> usize {
        self.format.stride() + usize::from(self.colored)
    }

    /// Decodes a startup page. Returns `None` for a page still in the file.
    pub fn resident(&self) -> Result<Option<TriangleData>> {
        match &self.data {
            Data::Resident(words) => self.unpack(words).map(Some),
            Data::File(..) => Ok(None),
        }
    }
    /// Read a complete group range, checking its checksum, lengths and indices.
    pub async fn read(&self) -> crate::voxels::Result<TriangleData> {
        let raw;
        let words = match &self.data {
            Data::Resident(words) => words.as_ref(),
            Data::File(source, s) => {
                let bytes = source.read(s.range()).await?;
                raw = rows::<u32>(&s.decode(&bytes)?)
                    .map_err(|_| Error::Invalid("bad page alignment"))?;
                &raw
            }
        };
        self.unpack(words)
            .map_err(|_| Error::Invalid("damaged triangle page"))
    }

    fn links(&self, raw: &[u32]) -> Result<Vec<(u32, u32)>> {
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let mut allowed = std::collections::HashSet::new();
        visit(
            &self.graph,
            self.parents.iter().map(|i| i - self.graph_start),
            &mut allowed,
        );
        let mut id = 0u32;
        let mut links = Vec::with_capacity(self.links);
        for &[delta, reference] in raw.as_chunks::<2>().0 {
            id = id.checked_add(delta).context("page vertex overflow")?;
            ensure!(
                (links.is_empty() || delta != 0) && id < self.totals[0] + self.totals[1],
                "bad page reference"
            );
            let word = reference & !FLAT;
            let first = self.graph.partition_point(|s| s.base <= word);
            let from = first.checked_sub(1).context("invalid page address")?;
            let span = &self.graph[from];
            ensure!(
                allowed.contains(&from)
                    && word < span.end
                    && (word - span.base).is_multiple_of(self.stride() as u32),
                "vertex is outside the page's coarser replacements"
            );
            links.push((id, (self.lod_base + word) | (reference & FLAT)));
        }
        Ok(links)
    }

    fn unpack(&self, data: &[u32]) -> Result<TriangleData> {
        let (stream, rows) = data.split_at(self.words);
        let (links, rows) = rows.split_at(self.links * 2);
        let (ids, vertices, _) =
            self.palette
                .split(rows, self.format, self.colored, self.totals)?;
        let mut palette = self.links(links)?;
        let stride = self.stride();
        palette.extend(ids.into_iter().enumerate().map(|(i, id)| {
            let flat = if vertices[i * stride + 3] == 0x8000_8000 {
                FLAT
            } else {
                0
            };
            (id, (self.vertex_base + (i * stride) as u32) | flat)
        }));
        if self.links > 0 {
            palette.sort_unstable_by_key(|entry| entry.0);
            ensure!(
                palette.windows(2).all(|w| w[0].0 != w[1].0),
                "duplicate page index"
            );
        }
        let mut result = vec![0u32; self.lists + self.triangles];
        let (mut lists, mut triangles) = result.split_at_mut(self.lists);
        let mut workspace = Workspace::default();
        let start = self.table[0].first_word;
        for row in self.table.iter() {
            let (v, rest) = lists.split_at_mut(row.vertex_count as usize);
            lists = rest;
            let (t, rest) = triangles.split_at_mut(row.triangle_count as usize);
            triangles = rest;
            decode(stream, start, row, v, t, &mut workspace)?;
            // Preserve the order for calculating a face normal even across page boundaries.
            for tri in t.iter_mut() {
                let [x, y, z, _] = tri.to_le_bytes().map(|n| n as usize);
                let low = v[x].min(v[y]).min(v[z]);
                let first = if v[y] == low {
                    1
                } else if v[z] == low {
                    2
                } else {
                    0
                };
                *tri |= first << 24;
            }
            for index in v.iter_mut() {
                let i = palette
                    .binary_search_by_key(index, |entry| entry.0)
                    .ok()
                    .context("missing vertex")?;
                let address = palette[i].1;
                t[0] |= address & FLAT;
                *index = address & !FLAT;
            }
        }
        result.extend_from_slice(vertices);
        Ok(TriangleData {
            words: result,
            first_triangle: self.first_triangle(),
        })
    }
}

fn decode(
    stream: &[u32],
    start: u32,
    row: &EncodedMeshlet,
    vertices: &mut [u32],
    triangles: &mut [u32],
    workspace: &mut Workspace,
) -> Result<()> {
    let first = (row.first_word - start) as usize;
    let bytes = &bytemuck::cast_slice(&stream[first..])[..row.bytes as usize];
    decode_meshlet_into(
        bytemuck::cast_slice_mut(vertices),
        row.vertex_count as usize,
        4,
        bytemuck::cast_slice_mut(triangles),
        row.triangle_count as usize,
        4,
        bytes,
        workspace,
    )?;
    ensure!(
        triangles.iter().all(|&t| t >> 24 == 0
            && t.to_le_bytes()[..3]
                .iter()
                .all(|&i| u32::from(i) < row.vertex_count)),
        "bad triangle indices"
    );
    Ok(())
}

impl Palette {
    fn words(self, stride: usize) -> usize {
        self.count * (1 + stride) + self.grown
    }
    fn split(
        self,
        words: &[u32],
        format: VertexFormat,
        colored: bool,
        [base, grown]: [u32; 2],
    ) -> Result<(Vec<u32>, &[u32], &[u32])> {
        let stride = format.stride() + usize::from(colored);
        ensure!(
            words.len() == self.words(stride) && self.grown <= self.count,
            "wrong vertex palette length"
        );
        let (deltas, rows) = words.split_at(self.count);
        let (rows, sources) = rows.split_at(self.count * stride);
        let mut id = 0u32;
        let mut ids = Vec::with_capacity(self.count);
        for (i, &step) in deltas.iter().enumerate() {
            id = id.checked_add(step).context("vertex index overflow")?;
            ensure!(
                (i == 0 || step != 0)
                    && id < base + grown
                    && (id >= base) == (i >= self.count - self.grown),
                "invalid page indices"
            );
            ids.push(id);
        }
        ensure!(sources.iter().all(|&id| id < base), "invalid growth source");
        for row in rows.chunks_exact(stride) {
            format.check_row(row)?;
        }
        Ok((ids, rows, sources))
    }
}

pub(super) struct Encoded {
    pub maps: Vec<Content<'static>>,
    pub pinned: Vec<Content<'static>>,
    pub rest: Vec<Content<'static>>,
}

fn content(kind: Kind, index: u32, words: Vec<u32>) -> Content<'static> {
    Content {
        kind: kind as u32,
        index,
        bytes: Cow::Owned(bytemuck::allocation::pod_collect_to_vec(&words)),
    }
}

fn meshlets(lod: &FileLod, groups: Range<usize>) -> Range<usize> {
    let list = &lod.hierarchy.groups;
    let last = list[groups.end - 1];
    list[groups.start].first_meshlet as usize..(last.first_meshlet + last.meshlet_count) as usize
}
fn stream(table: &[EncodedMeshlet]) -> Range<usize> {
    let last = table.last().unwrap();
    table[0].first_word as usize..last.first_word as usize + (last.bytes as usize).div_ceil(4)
}

// A simplification may drop a whole group. It has no physical replacement to request.
fn roots(lod: &FileLod) -> Vec<bool> {
    let mut roots = vec![true; lod.hierarchy.groups.len()];
    for m in &lod.hierarchy.meshlets {
        if m.source != u32::MAX {
            roots[m.source as usize] = false;
        }
    }
    roots
}

struct Input<'a> {
    lod: &'a FileLod,
    vertices: &'a PackedVertices,
    colors: Option<&'a Vec<VertexColor>>,
}
impl Input<'_> {
    fn append(&self, out: &mut Vec<u32>, ids: &[u32]) -> Palette {
        let mut prev = 0;
        for &i in ids {
            out.push(i - prev);
            prev = i;
        }
        let base = self.vertices.len();
        let stride = self.vertices.format().stride();
        let mut sources = Vec::new();
        for &i in ids {
            let extra = (i as usize).checked_sub(base).map(|j| self.lod.grown[j]);
            let src = extra.map_or(i, |g| g.vertex) as usize;
            let from = 1 + src * stride;
            let row = &self.vertices.words()[from..from + stride];
            if let Some(g) = extra {
                sources.push(g.vertex);
                out.extend(g.position.map(f32::to_bits));
                out.extend_from_slice(&row[3..]);
            } else {
                out.extend_from_slice(row);
            }
            if let Some(c) = self.colors {
                out.push(c[src].0);
            }
        }
        out.extend_from_slice(&sources);
        Palette {
            count: ids.len(),
            grown: sources.len(),
        }
    }
}

struct PageBytes {
    links: usize,
    groups: Range<usize>,
    pinned: bool,
    palette: Palette,
    data: Vec<u32>,
}
struct Cut {
    pages: Vec<PageBytes>,
    spare: Vec<u32>,
    meta: Vec<u32>,
}

// A page stays inside one build level. Consecutive groups keep the partitioner's spatial order.
fn cut(input: Input<'_>, target: usize) -> Result<Cut> {
    let lod = input.lod;
    let h = &lod.hierarchy;
    let format = input.vertices.format();
    let stride = format.stride() + usize::from(input.colors.is_some());
    let count = input.vertices.len();
    let mut used = vec![None; count + lod.grown.len()];
    let mut replacements = vec![vec![]; h.groups.len()];
    for m in &h.meshlets {
        if m.source != u32::MAX {
            replacements[m.source as usize].push(m.group as usize);
        }
    }
    let mut owner = vec![0; h.groups.len()];
    let mut ancestors = std::collections::HashSet::new();
    let mut graph: Vec<Span> = vec![];
    let mut address = 0u32;
    let mut seen = vec![false; used.len()];
    let mut ids = vec![];
    let mut workspace = Workspace::default();
    let roots = roots(lod);
    let mut end = h.groups.len();
    let mut pages = vec![];
    let mut words = 0;
    let mut v = [0u32; 256];
    let mut t = [0u32; 256];
    for g in (0..end).rev() {
        for row in &lod.table[meshlets(lod, g..g + 1)] {
            let v = &mut v[..row.vertex_count as usize];
            let t = &mut t[..row.triangle_count as usize];
            decode(&lod.stream, 0, row, v, t, &mut workspace)?;
            words += v.len() + t.len();
            for &i in v.iter() {
                let entry = seen
                    .get_mut(i as usize)
                    .context("meshlet index out of range")?;
                if !*entry {
                    *entry = true;

                    ids.push(i);
                    words += stride;
                }
            }
        }
        if g > 0
            && words * 4 < target
            && roots[g - 1] == roots[g]
            && h.groups[g - 1].level == h.groups[g].level
        {
            continue;
        }
        let groups = g..end;
        let table = &lod.table[meshlets(lod, groups.clone())];
        let mut data = lod.stream[stream(table)].to_vec();
        ids.sort_unstable();
        let current = pages.len();
        owner[groups.clone()].fill(current);
        let mut parents = replacements[groups.clone()]
            .iter()
            .flatten()
            .map(|&g| owner[g])
            .filter(|&j| j != current)
            .collect::<Vec<_>>();
        parents.sort_unstable();
        parents.dedup();
        visit(&graph, parents.iter().copied(), &mut ancestors);
        let mut local = vec![];
        let mut previous = 0;
        let mut links = 0;
        for id in ids.drain(..) {
            seen[id as usize] = false;
            let location = &mut used[id as usize];
            if let Some((page, word)) = *location
                && ancestors.contains(&page)
            {
                data.extend([id - previous, word]);
                previous = id;
                links += 1;
            } else {
                let source = (id as usize)
                    .checked_sub(count)
                    .map_or(id, |i| lod.grown[i].vertex);
                let flat = if input.vertices.words()[4 + source as usize * format.stride()]
                    == 0x8000_8000
                {
                    FLAT
                } else {
                    0
                };
                let word = address
                    .checked_add(u32::try_from(local.len() * stride)?)
                    .context("page address overflow")?;
                *location = Some((current, word | flat));
                local.push(id);
            }
        }
        let palette = input.append(&mut data, &local);
        let next = next_block(address, local.len(), stride)?;
        graph.push(Span {
            base: address,
            end: address + (local.len() * stride) as u32,
            parents,
        });
        address = next;
        pages.push(PageBytes {
            groups,
            pinned: roots[g],
            palette,
            data,
            links,
        });
        words = 0;
        end = g;
    }
    // Keep vertices not referenced by any meshlet for lossless full-file inspection.
    let missing: Vec<_> = used
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.is_none().then_some(i as u32))
        .collect();
    let mut spare = vec![];
    let unused = input.append(&mut spare, &missing);
    let meta = vec![
        format.header(),
        u32::try_from(count)?,
        u32::try_from(lod.grown.len())?,
        unused.count as u32,
        unused.grown as u32,
    ];
    Ok(Cut { pages, spare, meta })
}

pub(super) fn encode(file: &ModelFile, target: usize) -> Result<Encoded> {
    let count = file.lods.len();
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    #[cfg(feature = "parallel")]
    let lods = (0..count).into_par_iter();
    #[cfg(not(feature = "parallel"))]
    let lods = 0..count;
    let cuts = lods
        .map(|i| {
            let s = file.layout.lods[i].surface;
            cut(
                Input {
                    lod: &file.lods[i],
                    vertices: &file.vertices[&s],
                    colors: file.colors.get(&s),
                },
                target,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut pinned = vec![];
    let mut rest = vec![];
    let mut spare = vec![];
    let mut maps = vec![];
    let mut index = 0u32;
    for (i, mut cut) in cuts.into_iter().enumerate() {
        for page in cut.pages {
            cut.meta.extend([
                page.groups.start as u32,
                page.groups.len() as u32,
                page.palette.count as u32,
                page.palette.grown as u32,
                page.links as u32,
            ]);
            let list = if page.pinned { &mut pinned } else { &mut rest };
            list.push(content(Kind::Page, index, page.data));
            index = index.checked_add(1).context("too many pages")?;
        }
        if !cut.spare.is_empty() {
            spare.push(content(Kind::Unused, i as u32, cut.spare));
        }
        maps.push(content(Kind::PageMap, i as u32, cut.meta));
    }
    rest.extend(spare);
    Ok(Encoded { maps, pinned, rest })
}

pub(super) struct Open {
    pub pages: Vec<TrianglePage>,
    pub pinned: Vec<(Kind, u32)>,
    pub rest: Vec<(Kind, u32)>,
}

pub(super) fn open(
    file: &mut ModelFile,
    maps: Vec<Vec<u32>>,
    sections: &[&Section],
    start: &[u8],
    source: Option<&Arc<dyn RangeSource>>,
) -> Result<Open> {
    let mut open = Open {
        pages: vec![],
        pinned: vec![],
        rest: vec![],
    };
    let mut virtual_base = 0u32;
    let mut spare = vec![];
    let directory: HashMap<_, _> = sections.iter().map(|&&s| ((s.kind, s.index), s)).collect();
    let section = |k: Kind, i: u32, words: usize| -> Result<Section> {
        let s = *directory
            .get(&(k as u32, i))
            .context("missing geometry section")?;
        ensure!(s.decoded == words as u64 * 4, "wrong triangle page length");
        Ok(s)
    };
    let read = |s: Section| -> Result<Vec<u32>> {
        rows(&s.decode(s.within(start).context("missing triangle data")?)?)
    };
    ensure!(maps.len() == file.lods.len(), "missing page directory");
    for (i, map) in maps.into_iter().enumerate() {
        let info = &file.layout.lods[i];
        let surface = &file.layout.scene.surfaces[info.surface];
        let material = &file.layout.scene.materials[surface.material];
        let lod = &mut file.lods[i];
        let expected = lod.check_table(surface.triangles)?;
        ensure!(
            map.len() >= 10 && map.len().is_multiple_of(5),
            "bad page directory"
        );
        let format = [false, true]
            .map(|wide| VertexFormat::new(material, wide))
            .into_iter()
            .find(|f| f.header() == map[0])
            .context("unknown page format")?;
        let totals = [map[1], map[2]];
        let [base, grown] = totals;
        let total = base.checked_add(grown).context("too many vertices")? as usize;
        ensure!(
            base != 0 && (info.grow_to > 0. || grown == 0),
            "invalid growth count"
        );
        let colored = surface.vertex_colors;
        let stride = format.stride() + usize::from(colored);
        let unused = Palette {
            count: map[3] as usize,
            grown: map[4] as usize,
        };
        ensure!(
            unused.count <= total && unused.grown <= unused.count,
            "too many spare vertices"
        );
        let roots = roots(lod);
        let mut end = roots.len();
        let mut owner = vec![0; end];
        let first = open.pages.len();
        let mut supplied = unused.count;
        let lod_base = virtual_base;
        for desc in map[5..].as_chunks::<5>().0 {
            let links = desc[4] as usize;
            let index = u32::try_from(open.pages.len())?;
            let groups = desc[0] as usize..end;
            ensure!(
                groups.start < end && groups.len() == desc[1] as usize,
                "invalid page group range"
            );
            end = groups.start;
            owner[groups.clone()].fill(index as usize);
            let pinned = roots[end];
            ensure!(
                roots[groups.clone()].iter().all(|&v| v == pinned),
                "mixed root page"
            );
            let meshlets = meshlets(lod, groups.clone());
            let table = &lod.table[meshlets.clone()];
            let words = stream(table).len();
            let lists = table.iter().map(|r| r.vertex_count as usize).sum::<usize>();
            let triangles = table
                .iter()
                .map(|r| r.triangle_count as usize)
                .sum::<usize>();
            let palette = Palette {
                count: desc[2] as usize,
                grown: desc[3] as usize,
            };
            ensure!(
                (1..=lists.min(total)).contains(&(palette.count + links))
                    && palette.grown <= palette.count
                    && lists + triangles + palette.count * stride <= u32::MAX as usize,
                "bad page dimensions"
            );
            supplied += palette.count;
            let s = section(Kind::Page, index, words + 2 * links + palette.words(stride))?;
            let list = if pinned {
                &mut open.pinned
            } else {
                &mut open.rest
            };
            list.push((Kind::Page, index));
            let data = match source {
                Some(src) if !pinned => Data::File(src.clone(), s),
                _ => Data::Resident(read(s)?.into()),
            };
            let vertex_base = virtual_base;
            virtual_base = next_block(virtual_base, palette.count, stride)?;
            open.pages.push(TrianglePage {
                lod_base,
                vertex_base,
                links,
                graph: Arc::default(),
                graph_start: first,
                lod: i,
                groups,
                meshlets,
                pinned,
                parents: vec![],
                format,
                colored,
                palette,
                totals,
                table: table.into(),
                lists,
                triangles,
                words,
                data,
            });
        }
        ensure!(end == 0 && supplied >= total, "incomplete meshlet pages");
        for m in &lod.hierarchy.meshlets {
            if m.source == u32::MAX {
                continue;
            }
            let parent = owner[m.group as usize];
            let child = owner[m.source as usize];
            if child != parent {
                open.pages[child].parents.push(parent);
            }
        }
        for page in &mut open.pages[first..] {
            page.parents.sort_unstable();
            page.parents.dedup();
        }
        let graph: Arc<[Span]> = open.pages[first..]
            .iter()
            .map(|p| {
                let base = p.vertex_base - lod_base;
                Span {
                    base,
                    end: base + (p.palette.count * stride) as u32,
                    parents: p.parents.iter().map(|i| i - first).collect(),
                }
            })
            .collect();
        for page in &mut open.pages[first..] {
            page.graph = graph.clone();
        }
        let extra = if unused.count != 0 {
            spare.push((Kind::Unused, i as u32));
            Some(section(Kind::Unused, i as u32, unused.words(stride))?)
        } else {
            None
        };
        if source.is_none() {
            let mut data = Rebuild::new(totals, format, colored);
            lod.stream.resize(expected, 0);
            for page in &open.pages[first..] {
                let Data::Resident(raw) = &page.data else {
                    unreachable!()
                };
                let (stream_data, palette) = raw.split_at(page.words);
                lod.stream[stream(&page.table)].copy_from_slice(stream_data);
                let (links, palette) = palette.split_at(page.links * 2);
                page.links(links)?;
                data.insert(page.palette, palette)?;
            }
            if let Some(s) = extra {
                data.insert(unused, &read(s)?)?;
            }
            ensure!(data.seen.into_iter().all(|v| v), "missing vertex data");
            lod.grown = data.grown;
            let original = PackedVertices::from_words(data.words)?;
            if let Some(other) = file.vertices.insert(info.surface, original) {
                ensure!(
                    other == file.vertices[&info.surface],
                    "surface vertices differ between LODs"
                );
            }
            if colored && let Some(other) = file.colors.insert(info.surface, data.colors) {
                ensure!(
                    other == file.colors[&info.surface],
                    "surface colours differ between LODs"
                );
            }
        }
    }
    open.rest.extend(spare);
    Ok(open)
}

struct Rebuild {
    totals: [u32; 2],
    format: VertexFormat,
    colored: bool,
    words: Vec<u32>,
    colors: Vec<VertexColor>,
    grown: Vec<GrownVertex>,
    seen: Vec<bool>,
}
impl Rebuild {
    fn new(totals: [u32; 2], format: VertexFormat, colored: bool) -> Self {
        let [base, grown] = totals.map(|n| n as usize);
        let mut words = vec![0; 1 + base * format.stride()];
        words[0] = format.header();
        Self {
            totals,
            format,
            colored,
            words,
            colors: vec![VertexColor(0); if colored { base } else { 0 }],
            grown: vec![GrownVertex::zeroed(); grown],
            seen: vec![false; base + grown],
        }
    }
    fn insert(&mut self, palette: Palette, data: &[u32]) -> Result<()> {
        let (ids, rows, sources) = palette.split(data, self.format, self.colored, self.totals)?;
        let stride = self.format.stride();
        let mut sources = sources.iter();
        for (id, row) in ids
            .into_iter()
            .zip(rows.chunks_exact(stride + usize::from(self.colored)))
        {
            let seen = std::mem::replace(&mut self.seen[id as usize], true);
            if id >= self.totals[0] {
                let out = &mut self.grown[(id - self.totals[0]) as usize];
                let value = GrownVertex {
                    position: std::array::from_fn(|i| f32::from_bits(row[i])),
                    vertex: *sources.next().unwrap(),
                };
                ensure!(!seen || *out == value, "mismatched grown vertex");
                *out = value;
            } else {
                let first = 1 + id as usize * stride;
                let out = &mut self.words[first..first + stride];
                ensure!(!seen || out == &row[..stride], "mismatched border vertex");
                out.copy_from_slice(&row[..stride]);
                if self.colored {
                    let color = &mut self.colors[id as usize];
                    ensure!(!seen || color.0 == row[stride], "mismatched border colour");
                    color.0 = row[stride];
                }
            }
        }
        Ok(())
    }
}

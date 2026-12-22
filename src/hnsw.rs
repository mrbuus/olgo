//! Approximate nearest neighbours with a Hierarchical Navigable Small World graph
//! (Malkov and Yashunin, 2016), over int8 vectors compared by cosine.
//!
//! Deleting is in two steps. `delete` marks a node: searches still walk through it but
//! never return it. `consolidate` then unlinks marked nodes, reconnects their neighbours
//! to each other (as in FreshDiskANN), and re-inserts any node that became unreachable.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io;

use crate::codec::{Reader, Writer, corrupt};
use crate::kernel::dot_i8;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Links per node on the upper layers; layer 0 allows twice as many.
    pub m: usize,
    /// Candidate list size while inserting.
    pub ef_construction: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params { m: 16, ef_construction: 200 }
    }
}

const MAX_LEVEL: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Free,
    Live,
    Dead,
}

/// Similarity with a total order; vectors never contain NaN.
#[derive(Clone, Copy, PartialEq)]
struct Sim(f32);
impl Eq for Sim {}
impl PartialOrd for Sim {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Sim {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

pub struct Hnsw {
    dim: usize,
    params: Params,
    vectors: Vec<i8>,
    /// 1 / length of each int8 vector.
    inverse: Vec<f32>,
    state: Vec<State>,
    /// links[node][level]
    links: Vec<Vec<Vec<u32>>>,
    entry: Option<u32>,
    live: usize,
    dead: usize,
}

#[derive(Default)]
struct Visited {
    mark: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn start(&mut self, n: usize) {
        self.mark.resize(self.mark.len().max(n), 0);
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark.fill(0);
            self.epoch = 1;
        }
    }
    /// True the first time a node is seen.
    fn insert(&mut self, id: u32) -> bool {
        let slot = &mut self.mark[id as usize];
        std::mem::replace(slot, self.epoch) != self.epoch
    }
}

thread_local! {
    static VISITED: RefCell<Visited> = RefCell::default();
}

/// Scale a vector so that its largest component is 127. Cosine does not change with scale,
/// so nothing but the rounding error (about 0.2% per component) is lost.
pub fn quantize(v: &[f32]) -> Vec<i8> {
    let largest = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let scale = if largest > 0.0 { 127.0 / largest } else { 0.0 };
    v.iter().map(|x| (x * scale).round() as i8).collect()
}

fn inverse_length(v: &[i8]) -> f32 {
    let square = dot_i8(v, v);
    if square == 0 { 0.0 } else { 1.0 / (square as f32).sqrt() }
}

impl Hnsw {
    pub fn new(dim: usize, params: Params) -> Self {
        assert!(dim > 0 && params.m >= 2 && params.ef_construction >= params.m);
        Hnsw {
            dim,
            params,
            vectors: Vec::new(),
            inverse: Vec::new(),
            state: Vec::new(),
            links: Vec::new(),
            entry: None,
            live: 0,
            dead: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn contains(&self, id: u32) -> bool {
        self.state.get(id as usize) == Some(&State::Live)
    }

    /// True if `id` can be passed to `insert`.
    pub fn is_free(&self, id: u32) -> bool {
        self.state.get(id as usize).is_none_or(|s| *s == State::Free)
    }

    pub fn vector(&self, id: u32) -> &[i8] {
        &self.vectors[id as usize * self.dim..][..self.dim]
    }

    fn similarity(&self, a: &[i8], a_inverse: f32, b: u32) -> f32 {
        dot_i8(a, self.vector(b)) as f32 * a_inverse * self.inverse[b as usize]
    }

    fn capacity(&self, level: usize) -> usize {
        if level == 0 { 2 * self.params.m } else { self.params.m }
    }

    /// Geometric with ratio 1/m, derived from the id so that replaying a log is repeatable.
    fn level_of(&self, id: u32) -> usize {
        let mut z = u64::from(id).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let uniform = ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        ((-uniform.ln() / (self.params.m as f64).ln()) as usize).min(MAX_LEVEL)
    }

    /// Add a vector under an unused `id`. Ids should be small: storage is indexed by them.
    pub fn insert(&mut self, id: u32, vector: &[i8]) {
        assert_eq!(vector.len(), self.dim);
        assert!(self.is_free(id), "id {id} is in use");
        let slots = self.state.len().max(id as usize + 1);
        self.vectors.resize(slots * self.dim, 0);
        self.inverse.resize(slots, 0.0);
        self.state.resize(slots, State::Free);
        self.links.resize(slots, Vec::new());
        self.vectors[id as usize * self.dim..][..self.dim].copy_from_slice(vector);
        self.inverse[id as usize] = inverse_length(vector);
        self.state[id as usize] = State::Live;
        self.live += 1;
        self.connect(id);
    }

    /// Link a node whose vector is stored into the graph.
    fn connect(&mut self, id: u32) {
        let level = self.level_of(id);
        self.links[id as usize] = vec![Vec::new(); level + 1];
        let Some(entry) = self.entry else {
            self.entry = Some(id);
            return;
        };
        let vector = self.vector(id).to_vec();
        let inverse = self.inverse[id as usize];
        let top = self.links[entry as usize].len() - 1;
        let mut near = vec![(Sim(self.similarity(&vector, inverse, entry)), entry)];
        for l in (level + 1..=top).rev() {
            near = self.search_layer(&vector, inverse, &near, 1, l);
        }
        for l in (0..=level.min(top)).rev() {
            near = self.search_layer(&vector, inverse, &near, self.params.ef_construction, l);
            let usable: Vec<_> = near
                .iter()
                .copied()
                .filter(|&(_, n)| n != id && self.state[n as usize] == State::Live)
                .collect();
            let chosen = self.choose(&usable, self.params.m);
            for &n in &chosen {
                self.link(n, id, l);
            }
            self.links[id as usize][l] = chosen;
        }
        if level > top {
            self.entry = Some(id);
        }
    }

    /// Add the edge `from -> to`, dropping the least useful edge if `from` is full.
    fn link(&mut self, from: u32, to: u32, level: usize) {
        let capacity = self.capacity(level);
        let list = &mut self.links[from as usize][level];
        if list.contains(&to) {
            return;
        }
        list.push(to);
        if list.len() > capacity {
            let ids = std::mem::take(list);
            self.links[from as usize][level] = self.choose_for(from, ids, level);
        }
    }

    fn choose_for(&self, node: u32, ids: Vec<u32>, level: usize) -> Vec<u32> {
        let (v, inverse) = (self.vector(node), self.inverse[node as usize]);
        let mut near: Vec<_> = ids.into_iter().map(|n| (Sim(self.similarity(v, inverse, n)), n)).collect();
        near.sort_unstable_by_key(|&(s, n)| (Reverse(s), n));
        self.choose(&near, self.capacity(level))
    }

    /// Algorithm 4 of the paper. `near` is sorted, closest first. A candidate is kept only if
    /// it is closer to the new node than to every neighbour kept so far, which preserves links
    /// between clusters. Remaining places go to the closest rejected ones.
    fn choose(&self, near: &[(Sim, u32)], count: usize) -> Vec<u32> {
        let mut kept: Vec<u32> = Vec::with_capacity(count);
        let mut rejected = Vec::new();
        for &(sim, n) in near {
            if kept.len() == count {
                return kept;
            }
            let (v, inverse) = (self.vector(n), self.inverse[n as usize]);
            if kept.iter().all(|&k| self.similarity(v, inverse, k) < sim.0) {
                kept.push(n);
            } else {
                rejected.push(n);
            }
        }
        let places = count - kept.len();
        kept.extend(rejected.into_iter().take(places));
        kept
    }

    /// Best-first search of one layer. Returns up to `ef` nodes, closest first, dead included.
    fn search_layer(
        &self,
        q: &[i8],
        q_inverse: f32,
        from: &[(Sim, u32)],
        ef: usize,
        level: usize,
    ) -> Vec<(Sim, u32)> {
        VISITED.with_borrow_mut(|seen| {
            seen.start(self.state.len());
            let mut open: BinaryHeap<(Sim, u32)> = BinaryHeap::new();
            let mut best: BinaryHeap<Reverse<(Sim, u32)>> = BinaryHeap::new();
            // Dead nodes are only stepping stones, so they must not use up places in `best`.
            let mut live = 0usize;
            for &(s, n) in from {
                if seen.insert(n) {
                    open.push((s, n));
                    best.push(Reverse((s, n)));
                    live += usize::from(self.state[n as usize] == State::Live);
                }
            }
            while let Some((s, n)) = open.pop() {
                if live >= ef && best.peek().is_some_and(|worst| s < worst.0.0) {
                    break;
                }
                for &next in &self.links[n as usize][level] {
                    if !seen.insert(next) {
                        continue;
                    }
                    let s = Sim(self.similarity(q, q_inverse, next));
                    if live < ef || best.peek().is_none_or(|worst| s > worst.0.0) {
                        open.push((s, next));
                        best.push(Reverse((s, next)));
                        live += usize::from(self.state[next as usize] == State::Live);
                        while live > ef {
                            let Some(Reverse((_, out))) = best.pop() else { break };
                            live -= usize::from(self.state[out as usize] == State::Live);
                        }
                    }
                }
            }
            let mut found: Vec<_> = best.into_iter().map(|r| r.0).collect();
            found.sort_unstable_by_key(|&(s, n)| (Reverse(s), n));
            found
        })
    }

    /// The `k` live nodes most similar to `q`, approximately. Larger `ef` is slower and better.
    pub fn search(&self, q: &[i8], k: usize, ef: usize) -> Vec<(u32, f32)> {
        assert_eq!(q.len(), self.dim);
        let Some(entry) = self.entry else { return Vec::new() };
        let inverse = inverse_length(q);
        let mut near = vec![(Sim(self.similarity(q, inverse, entry)), entry)];
        for l in (1..self.links[entry as usize].len()).rev() {
            near = self.search_layer(q, inverse, &near, 1, l);
        }
        let found = self.search_layer(q, inverse, &near, ef.max(k), 0);
        found.into_iter().filter(|&(_, n)| self.contains(n)).take(k).map(|(s, n)| (n, s.0)).collect()
    }

    /// The exact answer, by comparing with every live node.
    pub fn search_exact(&self, q: &[i8], k: usize) -> Vec<(u32, f32)> {
        assert_eq!(q.len(), self.dim);
        let inverse = inverse_length(q);
        let mut best: BinaryHeap<Reverse<(Sim, Reverse<u32>)>> = BinaryHeap::new();
        for id in 0..self.state.len() as u32 {
            if self.state[id as usize] == State::Live {
                best.push(Reverse((Sim(self.similarity(q, inverse, id)), Reverse(id))));
                if best.len() > k {
                    best.pop();
                }
            }
        }
        best.into_sorted_vec().into_iter().map(|Reverse((s, Reverse(id)))| (id, s.0)).collect()
    }

    /// Hide a node from results. Its id stays taken until `consolidate`.
    pub fn delete(&mut self, id: u32) -> bool {
        let live = self.contains(id);
        if live {
            self.state[id as usize] = State::Dead;
            self.live -= 1;
            self.dead += 1;
        }
        live
    }

    /// Unlink deleted nodes, erase their vectors and free their ids.
    pub fn consolidate(&mut self) {
        if self.dead > 0 {
            for node in 0..self.links.len() as u32 {
                if self.state[node as usize] != State::Live {
                    continue;
                }
                for level in 0..self.links[node as usize].len() {
                    if self.links[node as usize][level].iter().any(|&n| !self.contains(n)) {
                        let ids = self.around(node, level);
                        self.links[node as usize][level] = self.choose_for(node, ids, level);
                    }
                }
            }
            for id in 0..self.state.len() {
                if self.state[id] == State::Dead {
                    self.state[id] = State::Free;
                    self.links[id] = Vec::new();
                    self.vectors[id * self.dim..][..self.dim].fill(0);
                    self.inverse[id] = 0.0;
                }
            }
            self.dead = 0;
            self.entry = (0..self.links.len())
                .filter(|&i| self.state[i] == State::Live)
                .max_by_key(|&i| (self.links[i].len(), Reverse(i)))
                .map(|i| i as u32);
        }
        // Pruning can also strand a node without any deletion, so this always runs.
        let Some(entry) = self.entry else { return };
        let mut seen = vec![false; self.state.len()];
        self.spread(entry, &mut seen);
        for id in 0..self.state.len() as u32 {
            if self.contains(id) && !seen[id as usize] {
                self.rescue(id);
                self.spread(id, &mut seen);
            }
        }
    }

    /// Live neighbours of `node`, looking through dead ones until enough are found.
    fn around(&self, node: u32, level: usize) -> Vec<u32> {
        let mut seen = vec![node];
        let mut live = Vec::new();
        let mut next = 0;
        while next < seen.len() && (next == 0 || live.len() < 4 * self.capacity(level)) {
            for &n in &self.links[seen[next] as usize][level] {
                if self.contains(n) {
                    if n != node && !live.contains(&n) {
                        live.push(n);
                    }
                } else if !seen.contains(&n) {
                    seen.push(n);
                }
            }
            next += 1;
        }
        live
    }

    /// Mark everything that can be reached from `from` on layer 0.
    fn spread(&self, from: u32, seen: &mut [bool]) {
        seen[from as usize] = true;
        let mut open = vec![from];
        while let Some(n) = open.pop() {
            for &next in &self.links[n as usize][0] {
                if !std::mem::replace(&mut seen[next as usize], true) {
                    open.push(next);
                }
            }
        }
    }

    /// Give a stranded node an incoming edge from a close reachable node. If that node is
    /// full, the new node takes over one of its edges, so nothing else becomes stranded:
    /// `host -> far` turns into `host -> id -> far`.
    fn rescue(&mut self, id: u32) {
        let (vector, inverse) = (self.vector(id).to_vec(), self.inverse[id as usize]);
        let entry = self.entry.expect("a live node exists");
        let from = [(Sim(self.similarity(&vector, inverse, entry)), entry)];
        let near = self.search_layer(&vector, inverse, &from, self.params.ef_construction, 0);
        let capacity = self.capacity(0);
        let roomy = near.iter().find(|n| self.links[n.1 as usize][0].len() < capacity);
        let host = roomy.unwrap_or(&near[0]).1 as usize;
        if self.links[host][0].len() >= capacity {
            let (v, v_inverse) = (self.vector(host as u32), self.inverse[host]);
            let list = &self.links[host][0];
            let far = (0..list.len())
                .min_by_key(|&i| Sim(self.similarity(v, v_inverse, list[i])))
                .expect("a full list is not empty");
            let far = self.links[host][0].swap_remove(far);
            let own = &mut self.links[id as usize][0];
            if !own.contains(&far) {
                own.truncate(capacity - 1);
                own.push(far);
            }
        }
        self.links[host][0].push(id);
    }

    pub fn write(&self, w: &mut Writer) {
        assert_eq!(self.dead, 0, "consolidate before writing");
        for n in [self.dim, self.params.m, self.params.ef_construction, self.state.len()] {
            w.var(n as u64);
        }
        w.var(self.entry.map_or(0, |e| u64::from(e) + 1));
        for id in 0..self.state.len() {
            w.var(self.links[id].len() as u64); // zero marks a free slot
            if self.state[id] == State::Live {
                w.i8s(self.vector(id as u32));
                for list in &self.links[id] {
                    w.var(list.len() as u64);
                    list.iter().for_each(|&n| w.var(u64::from(n)));
                }
            }
        }
    }

    pub fn read(r: &mut Reader) -> io::Result<Self> {
        let (dim, m, ef) = (r.var()? as usize, r.var()? as usize, r.var()? as usize);
        if !(1..=65_536).contains(&dim) || !(2..=512).contains(&m) || ef < m || ef > 1 << 20 {
            return Err(corrupt("vector index parameters"));
        }
        let slots = r.count()?;
        let mut h = Hnsw::new(dim, Params { m, ef_construction: ef });
        let entry = r.var32()?;
        for id in 0..slots {
            let levels = r.var()? as usize;
            if levels > MAX_LEVEL + 1 {
                return Err(corrupt("graph level"));
            }
            let mut links = Vec::with_capacity(levels);
            if levels > 0 {
                h.vectors.extend(r.i8s(dim)?);
                for level in 0..levels {
                    let n = r.count()?;
                    if n > h.capacity(level) {
                        return Err(corrupt("too many links"));
                    }
                    links.push((0..n).map(|_| r.var32()).collect::<io::Result<Vec<_>>>()?);
                }
                h.live += 1;
                h.state.push(State::Live);
            } else {
                h.vectors.resize((id + 1) * dim, 0);
                h.state.push(State::Free);
            }
            h.inverse.push(inverse_length(&h.vectors[id * dim..]));
            h.links.push(links);
        }
        // Every edge must lead to a live node that exists on that level.
        for links in &h.links {
            for (level, list) in links.iter().enumerate() {
                if list.iter().any(|&n| h.links.get(n as usize).is_none_or(|l| l.len() <= level)) {
                    return Err(corrupt("link to a missing node"));
                }
            }
        }
        h.entry = entry.checked_sub(1);
        match h.entry {
            None if h.live == 0 => {}
            Some(e) if h.contains(e) => {
                let top = h.links[e as usize].len();
                if h.links.iter().any(|l| l.len() > top) {
                    return Err(corrupt("entry point"));
                }
            }
            _ => return Err(corrupt("entry point")),
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic clustered vectors, closer to real embeddings than uniform noise.
    pub fn sample(n: usize, dim: usize, seed: u64) -> Vec<Vec<i8>> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let centres: Vec<Vec<f32>> = (0..20).map(|_| (0..dim).map(|_| next()).collect()).collect();
        (0..n)
            .map(|i| {
                let v: Vec<f32> = centres[i % 20].iter().map(|c| c + 0.6 * next()).collect();
                quantize(&v)
            })
            .collect()
    }

    fn all_reachable(h: &Hnsw) -> bool {
        let mut seen = vec![false; h.state.len()];
        h.spread(h.entry.unwrap(), &mut seen);
        (0..seen.len()).all(|i| seen[i] == (h.state[i] == State::Live))
    }

    fn build(data: &[Vec<i8>]) -> Hnsw {
        let mut h = Hnsw::new(data[0].len(), Params { m: 8, ef_construction: 80 });
        for (i, v) in data.iter().enumerate() {
            h.insert(i as u32, v);
        }
        h
    }

    fn recall(h: &Hnsw, queries: &[Vec<i8>], ef: usize) -> f64 {
        let mut hits = 0;
        for q in queries {
            let exact: Vec<u32> = h.search_exact(q, 10).iter().map(|r| r.0).collect();
            hits += h.search(q, 10, ef).iter().filter(|r| exact.contains(&r.0)).count();
        }
        hits as f64 / (10 * queries.len()) as f64
    }

    /// Structural rules that must hold after any sequence of operations.
    fn check(h: &Hnsw) {
        for (id, levels) in h.links.iter().enumerate() {
            for (level, list) in levels.iter().enumerate() {
                assert!(list.len() <= h.capacity(level));
                assert!(!list.contains(&(id as u32)), "self link");
                let mut unique = list.clone();
                unique.sort_unstable();
                unique.dedup();
                assert_eq!(unique.len(), list.len(), "duplicate link");
                assert!(list.iter().all(|&n| h.links[n as usize].len() > level));
            }
        }
        assert_eq!(h.live, h.state.iter().filter(|s| **s == State::Live).count());
    }

    #[test]
    fn finds_what_brute_force_finds() {
        let data = sample(3200, 32, 1);
        let h = build(&data[..3000]);
        check(&h);
        assert!(recall(&h, &data[3000..], 100) > 0.97);
        for i in (0..3000).step_by(97) {
            assert!((h.search(&data[i], 1, 50)[0].1 - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn empty_single_and_zero_vectors() {
        let mut h = Hnsw::new(4, Params::default());
        assert!(h.search(&[1, 2, 3, 4], 5, 10).is_empty());
        h.consolidate();
        h.insert(3, &[0; 4]);
        assert_eq!(h.search(&[1, 2, 3, 4], 5, 10), [(3, 0.0)]);
        assert!(h.delete(3));
        assert!(!h.delete(3) && !h.delete(99));
        assert!(h.search(&[1, 2, 3, 4], 5, 10).is_empty());
        h.consolidate();
        assert!(h.is_free(3));
        h.insert(3, &[1; 4]);
        assert_eq!(h.search(&[1; 4], 5, 10).len(), 1);
    }

    #[test]
    fn deleted_nodes_never_come_back() {
        let data = sample(2200, 24, 2);
        let mut h = build(&data[..2000]);
        for id in (0..2000).filter(|i| i % 3 == 0) {
            h.delete(id);
        }
        let ok = |h: &Hnsw| {
            for q in &data[2000..] {
                let found = h.search(q, 10, 60);
                assert_eq!(found.len(), 10);
                assert!(found.iter().all(|r| r.0 % 3 != 0));
            }
            recall(h, &data[2000..], 100)
        };
        assert!(ok(&h) > 0.95, "before consolidation");
        h.consolidate();
        check(&h);
        assert!(ok(&h) > 0.95, "after consolidation");
    }

    #[test]
    fn survives_deleting_whole_clusters() {
        let data = sample(2000, 24, 3);
        let mut h = build(&data);
        // Vector i belongs to cluster i % 20; leave only two clusters, then only one node.
        for id in (0..2000).filter(|i| i % 20 > 1) {
            h.delete(id);
        }
        h.consolidate();
        check(&h);
        assert!(all_reachable(&h));
        assert_eq!(h.search(&data[0], 200, 200).len(), 200);
        for id in 1..2000 {
            h.delete(id);
        }
        h.consolidate();
        assert_eq!(h.search(&data[5], 10, 10).iter().map(|r| r.0).collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn recall_holds_under_churn() {
        let data = sample(6200, 24, 4);
        let mut h = build(&data[..2000]);
        for round in 0..4 {
            for i in 0..1000 {
                h.delete((round * 500 + i) as u32 % 2000);
            }
            h.consolidate();
            for i in 0..1000 {
                h.insert((round * 500 + i) as u32 % 2000, &data[2000 + round * 1000 + i]);
            }
            check(&h);
        }
        assert_eq!(h.len(), 2000);
        assert!(recall(&h, &data[6000..], 100) > 0.95);
    }

    #[test]
    fn duplicates_stay_reachable() {
        let mut h = Hnsw::new(8, Params { m: 4, ef_construction: 20 });
        for id in 0..500 {
            h.insert(id, &[1, 2, 3, 4, 5, 6, 7, 8]);
        }
        h.consolidate();
        assert!(all_reachable(&h));
        assert_eq!(h.search(&[1; 8], 500, 500).len(), 500);
    }

    #[test]
    fn serialised_graph_answers_the_same() {
        let data = sample(900, 16, 5);
        let mut h = build(&data[..800]);
        for id in 100..200 {
            h.delete(id);
        }
        h.consolidate();
        let mut w = Writer::default();
        h.write(&mut w);
        let back = Hnsw::read(&mut Reader(&w.0)).unwrap();
        for q in &data[800..] {
            assert_eq!(h.search(q, 10, 40), back.search(q, 10, 40));
        }
        for cut in (0..w.0.len()).step_by(211) {
            assert!(Hnsw::read(&mut Reader(&w.0[..cut])).is_err());
        }
    }
}

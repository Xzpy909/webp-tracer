//! Encoding a picture as a VP8 key frame.

use super::bool_writer::BoolWriter;
use super::costs::{
    block_mode_path, chroma_mode_bits, dequantize, luma_mode_bits, visit_bits, Costs, TokenBit,
};
use super::dct::{forward_dct, forward_wht, inverse_wht, Block};
use super::loop_filter::Strength;
use super::predict::{predict, predict_block, BlockMode, Mode, Workspace, STRIDE};
use super::quantize::{quantize_best, quantize_simply, BlockContext};
use super::tables::{
    CoefficientProbabilities, BLOCK_MODES, COEFFICIENT_UPDATES, DEFAULT_COEFFICIENTS,
};
use super::{
    apply_filter, block_offset, load_edges, load_top_right, store_block, FilterHeader, LumaMode,
    Neighbours, Plane, Residual, Steps, START_CODE,
};
use crate::Effort;

/// The types of blocks, as the tables of probabilities number them.
const LUMA_WITHOUT_DC: usize = 0;
const LUMA_DC: usize = 1;
const CHROMA: usize = 2;
const LUMA: usize = 3;

/// The compressed header and the modes have to fit in fewer bytes than this.
const FIRST_PARTITION_LIMIT: usize = 1 << 19;

/// What each [`Effort`] stands for.
#[derive(Clone, Copy)]
struct Settings {
    /// How often to encode the picture, each time with probabilities from the time before.
    passes: usize,
    /// How many of the ten modes to try out fully for each 4x4 block.
    block_modes: usize,
    /// Whether to weigh errors against bits for the levels of the chosen modes.
    optimize_final_levels: bool,
    /// Whether to do that while choosing the modes as well.
    optimize_all_levels: bool,
    /// Whether to measure which filter level is best, instead of guessing it.
    search_filter: bool,
}

impl Settings {
    fn new(effort: Effort) -> Self {
        match effort {
            Effort::Fast => Settings {
                passes: 1,
                block_modes: 2,
                optimize_final_levels: false,
                optimize_all_levels: false,
                search_filter: false,
            },
            Effort::Default => Settings {
                passes: 2,
                block_modes: 4,
                optimize_final_levels: true,
                optimize_all_levels: false,
                search_filter: true,
            },
            Effort::Best => Settings {
                passes: 3,
                block_modes: 10,
                optimize_final_levels: true,
                optimize_all_levels: true,
                search_filter: true,
            },
        }
    }
}

/// Which modes may be used. Fewer of them make the first partition smaller.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AllowedModes {
    All,
    WholeBlocks,
    OnlyAverage,
}

/// The quantizer index, from 0 (finest) to 127, for a quality from 0 to 100.
fn quantizer_index(quality: f32) -> i32 {
    // The same curve as in libwebp, so that the same number gives a similar quality.
    let quality = quality / 100.0;
    let linear = if quality < 0.75 {
        quality * (2.0 / 3.0)
    } else {
        2.0 * quality - 1.0
    };
    (127.0 * (1.0 - linear.cbrt())).round() as i32
}

/// The levels of a block and what it takes to write them.
struct CodedBlock {
    levels: Block,
    context: BlockContext,
}

/// The choices made for a macroblock.
struct CodedMacroblock {
    luma: LumaMode,
    chroma: Mode,
    /// How many of the coded blocks belong to it. Zero if all of its levels are zero.
    blocks: usize,
}

/// A way to code a part of a macroblock, with the pixels that a decoder will get.
struct Trial<const BLOCKS: usize> {
    levels: [Block; BLOCKS],
    has_coefficients: [bool; BLOCKS],
    /// Squared errors, plus the bits at their exchange rate.
    score: f32,
}

#[inline]
fn squared_error(work: &[u8], source: &[u8], source_stride: usize, size: usize) -> f32 {
    let rows = work.chunks(STRIDE).zip(source.chunks(source_stride));
    rows.take(size)
        .map(|(a, b)| {
            let pairs = a[..size].iter().zip(&b[..size]);
            pairs
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).pow(2))
                .sum::<i32>()
        })
        .sum::<i32>() as f32
}

/// The coefficients of what the prediction in `work` leaves of the source.
#[inline]
fn transform_difference(work: &[u8], source: &[u8], source_stride: usize) -> Block {
    let mut differences = [0; 16];
    for y in 0..4 {
        let predicted = &work[y * STRIDE..][..4];
        let wanted = &source[y * source_stride..][..4];
        for x in 0..4 {
            differences[4 * y + x] = i16::from(wanted[x]) - i16::from(predicted[x]);
        }
    }
    forward_dct(&differences)
}

/// Codes the picture once with fixed probabilities.
struct Pass<'a> {
    source: &'a [Plane; 3],
    mbs_wide: usize,
    mbs_high: usize,
    settings: Settings,
    allowed: AllowedModes,
    steps: Steps,
    costs: Costs,
    /// How much squared error one bit is worth.
    lambda: f32,
    decoded: [Plane; 3],
    macroblocks: Vec<CodedMacroblock>,
    blocks: Vec<CodedBlock>,
}

impl Pass<'_> {
    fn run(&mut self) {
        let mut top_modes = vec![[BlockMode::Dc; 4]; self.mbs_wide];
        let mut top = vec![Neighbours::default(); self.mbs_wide];
        for mb_y in 0..self.mbs_high {
            let mut left_modes = [BlockMode::Dc; 4];
            let mut left = Neighbours::default();
            for mb_x in 0..self.mbs_wide {
                self.code_macroblock(
                    (mb_x, mb_y),
                    (&mut top_modes[mb_x], &mut left_modes),
                    (&mut top[mb_x], &mut left),
                );
            }
        }
    }

    fn code_macroblock(
        &mut self,
        (mb_x, mb_y): (usize, usize),
        (top_modes, left_modes): (&mut [BlockMode; 4], &mut [BlockMode; 4]),
        (top, left): (&mut Neighbours, &mut Neighbours),
    ) {
        let first_block = self.blocks.len();
        let (x, y) = (mb_x * 16, mb_y * 16);
        let mut edges: Workspace = [0; 17 * STRIDE];
        load_edges(&mut edges, &self.decoded[0], x, y, 16);
        load_top_right(&mut edges, &self.decoded[0], x, y);

        let (whole_mode, whole, whole_pixels) = self.try_whole(&edges, (mb_x, mb_y), top, left);
        let blocks = if self.allowed == AllowedModes::All {
            self.try_blocks(
                &edges,
                (x, y),
                (top_modes, left_modes),
                (top, left),
                whole.score,
            )
        } else {
            None
        };
        let luma = if let Some((modes, trial, pixels)) = blocks {
            for (i, (levels, has_coefficients)) in trial
                .levels
                .into_iter()
                .zip(trial.has_coefficients)
                .enumerate()
            {
                let (top, left) = (&mut top.luma[i % 4], &mut left.luma[i / 4]);
                self.push_block(levels, has_coefficients, (LUMA, 0), top, left);
            }
            for i in 0..4 {
                top_modes[i] = modes[12 + i];
                left_modes[i] = modes[4 * i + 3];
            }
            store_block(&pixels, &mut self.decoded[0], x, y, 16);
            LumaMode::Blocks(modes)
        } else {
            *top_modes = [whole_mode.into(); 4];
            *left_modes = [whole_mode.into(); 4];
            for (i, (levels, has_coefficients)) in whole
                .levels
                .into_iter()
                .zip(whole.has_coefficients)
                .enumerate()
            {
                let (kind, top, left) = match i.checked_sub(1) {
                    None => ((LUMA_DC, 0), &mut top.luma_dc, &mut left.luma_dc),
                    Some(i) => (
                        (LUMA_WITHOUT_DC, 1),
                        &mut top.luma[i % 4],
                        &mut left.luma[i / 4],
                    ),
                };
                self.push_block(levels, has_coefficients, kind, top, left);
            }
            store_block(&whole_pixels, &mut self.decoded[0], x, y, 16);
            LumaMode::Whole(whole_mode)
        };

        let chroma = self.code_chroma((mb_x, mb_y), top, left);
        let coded = &self.blocks[first_block..];
        if coded.iter().all(|b| b.levels == [0; 16]) {
            // It is marked as empty, which changes the neighbours just as the zeros did.
            self.blocks.truncate(first_block);
        }
        self.macroblocks.push(CodedMacroblock {
            luma,
            chroma,
            blocks: self.blocks.len() - first_block,
        });
    }

    fn push_block(
        &mut self,
        levels: Block,
        has_coefficients: bool,
        (block_type, first): (usize, usize),
        top: &mut bool,
        left: &mut bool,
    ) {
        self.blocks.push(CodedBlock {
            levels,
            context: BlockContext {
                block_type,
                first,
                context: usize::from(*top) + usize::from(*left),
            },
        });
        *top = has_coefficients;
        *left = has_coefficients;
    }

    fn quantize(
        &self,
        coefficients: &Block,
        steps: [i32; 2],
        block: BlockContext,
        is_final: bool,
    ) -> Block {
        let optimize =
            self.settings.optimize_all_levels || (is_final && self.settings.optimize_final_levels);
        if !optimize {
            return quantize_simply(coefficients, steps, block.first);
        }
        // A squared error in a coefficient is four times the one in the pixels, and another four
        // times that in the second level.
        let scale = if block.block_type == LUMA_DC {
            16.0
        } else {
            4.0
        };
        // Dropping coefficients blurs, so bits count less here than between modes.
        let lambda = 0.6 * scale * self.lambda;
        quantize_best(coefficients, steps, &self.costs, lambda, block)
    }

    /// Finds the best way to predict the luma as a whole.
    fn try_whole(
        &self,
        edges: &Workspace,
        (mb_x, mb_y): (usize, usize),
        top: &Neighbours,
        left: &Neighbours,
    ) -> (Mode, Trial<17>, Workspace) {
        let modes: &[Mode] = if self.allowed == AllowedModes::OnlyAverage {
            &[Mode::Dc]
        } else {
            &Mode::ALL
        };
        let attempt = |mode: Mode, is_final: bool| {
            let mut work = *edges;
            predict(&mut work, 16, mode, mb_y > 0, mb_x > 0);
            let trial = self.code_whole(&mut work, (mb_x, mb_y), (top, left), mode, is_final);
            (mode, trial, work)
        };
        let mut best = attempt(modes[0], false);
        for &mode in &modes[1..] {
            let next = attempt(mode, false);
            if next.1.score < best.1.score {
                best = next;
            }
        }
        if self.settings.optimize_final_levels && !self.settings.optimize_all_levels {
            best = attempt(best.0, true);
        }
        best
    }

    /// Codes the luma from the prediction in `work`, which gets the decoded pixels.
    fn code_whole(
        &self,
        work: &mut Workspace,
        (mb_x, mb_y): (usize, usize),
        (top, left): (&Neighbours, &Neighbours),
        mode: Mode,
        is_final: bool,
    ) -> Trial<17> {
        let plane = &self.source[0];
        let source = &plane.pixels[mb_y * 16 * plane.stride + mb_x * 16..];
        let mut trial = Trial {
            levels: [[0; 16]; 17],
            has_coefficients: [false; 17],
            score: 0.0,
        };
        let coefficients: [Block; 16] = std::array::from_fn(|i| {
            let from = (i / 4 * plane.stride + i % 4) * 4;
            transform_difference(&work[block_offset(i, 4)..], &source[from..], plane.stride)
        });
        let context = BlockContext {
            block_type: LUMA_DC,
            first: 0,
            context: usize::from(top.luma_dc) + usize::from(left.luma_dc),
        };
        let second = forward_wht(&coefficients.map(|c| c[0]));
        let levels = self.quantize(&second, self.steps.luma_dc, context, is_final);
        let mut bits = self.costs.bits(&luma_mode_bits(mode)) + self.costs.bits(&[(true, 145)]);
        bits += self.costs.block(&levels, LUMA_DC, 0, context.context);
        let first_coefficients = inverse_wht(&dequantize(&levels, self.steps.luma_dc));
        trial.has_coefficients[0] = levels != [0; 16];
        trial.levels[0] = levels;

        let (mut top, mut left) = (top.luma, left.luma);
        for (i, coefficients) in coefficients.iter().enumerate() {
            let (top, left) = (&mut top[i % 4], &mut left[i / 4]);
            let context = BlockContext {
                block_type: LUMA_WITHOUT_DC,
                first: 1,
                context: usize::from(*top) + usize::from(*left),
            };
            let levels = self.quantize(coefficients, self.steps.luma, context, is_final);
            bits += self
                .costs
                .block(&levels, LUMA_WITHOUT_DC, 1, context.context);
            let has_ac = levels != [0; 16];
            let mut decoded = dequantize(&levels, self.steps.luma);
            decoded[0] = first_coefficients[i];
            let residual = Residual {
                coefficients: decoded,
                has_ac,
            };
            residual.add_to(&mut work[block_offset(i, 4)..], STRIDE);
            *top = has_ac;
            *left = has_ac;
            trial.levels[i + 1] = levels;
            trial.has_coefficients[i + 1] = has_ac;
        }
        let error = squared_error(&work[block_offset(0, 4)..], source, plane.stride, 16);
        trial.score = error + self.lambda * bits;
        trial
    }

    /// Finds the best way to predict each 4x4 block of the luma.
    ///
    /// Gives up as soon as the score is not below `limit`.
    fn try_blocks(
        &self,
        edges: &Workspace,
        (x, y): (usize, usize),
        (top_modes, left_modes): (&[BlockMode; 4], &[BlockMode; 4]),
        (top, left): (&Neighbours, &Neighbours),
        limit: f32,
    ) -> Option<([BlockMode; 16], Trial<16>, Workspace)> {
        let plane = &self.source[0];
        let mut work = *edges;
        let mut modes = [BlockMode::Dc; 16];
        let mut trial = Trial {
            levels: [[0; 16]; 16],
            has_coefficients: [false; 16],
            score: self.lambda * self.costs.bits(&[(false, 145)]),
        };
        let (mut top_modes, mut left_modes) = (*top_modes, *left_modes);
        let (mut top, mut left) = (top.luma, left.luma);
        for (i, chosen_mode) in modes.iter_mut().enumerate() {
            let (column, row) = (i % 4, i / 4);
            let at = block_offset(i, 4);
            let source = &plane.pixels[(y + 4 * row) * plane.stride + x + 4 * column..];
            let mode_costs = self.costs.block_mode(top_modes[column], left_modes[row]);
            let context = BlockContext {
                block_type: LUMA,
                first: 0,
                context: usize::from(top[column]) + usize::from(left[row]),
            };
            // The modes whose prediction alone is closest are the most promising.
            let mut order = BlockMode::ALL.map(|mode| (0.0, mode));
            if self.settings.block_modes < order.len() {
                for (score, mode) in &mut order {
                    predict_block(&mut work, at, *mode);
                    *score = squared_error(&work[at..], source, plane.stride, 4)
                        + self.lambda * mode_costs[*mode as usize];
                }
                order.sort_by(|a, b| a.0.total_cmp(&b.0));
            }

            let attempt = |work: &mut Workspace, mode: BlockMode, is_final: bool| {
                predict_block(work, at, mode);
                let coefficients = transform_difference(&work[at..], source, plane.stride);
                let levels = self.quantize(&coefficients, self.steps.luma, context, is_final);
                let residual = Residual {
                    coefficients: dequantize(&levels, self.steps.luma),
                    has_ac: levels[1..] != [0; 15],
                };
                residual.add_to(&mut work[at..], STRIDE);
                let bits =
                    mode_costs[mode as usize] + self.costs.block(&levels, LUMA, 0, context.context);
                let error = squared_error(&work[at..], source, plane.stride, 4);
                (error + self.lambda * bits, mode, levels)
            };
            let mut best = (f32::INFINITY, BlockMode::Dc, [0; 16]);
            for &(_, mode) in order.iter().take(self.settings.block_modes) {
                let next = attempt(&mut work, mode, false);
                if next.0 < best.0 {
                    best = next;
                }
            }
            // The last attempt has to be the one to keep, as it leaves its pixels.
            let (score, mode, levels) = attempt(&mut work, best.1, true);
            trial.score += score;
            if trial.score >= limit {
                return None;
            }
            let has_coefficients = levels != [0; 16];
            *chosen_mode = mode;
            trial.levels[i] = levels;
            trial.has_coefficients[i] = has_coefficients;
            (top_modes[column], left_modes[row]) = (mode, mode);
            (top[column], left[row]) = (has_coefficients, has_coefficients);
        }
        Some((modes, trial, work))
    }

    /// Finds the best way to predict both chroma channels, and codes them.
    fn code_chroma(
        &mut self,
        (mb_x, mb_y): (usize, usize),
        top: &mut Neighbours,
        left: &mut Neighbours,
    ) -> Mode {
        let (x, y) = (mb_x * 8, mb_y * 8);
        let edges = [1, 2].map(|channel: usize| {
            let mut edges: Workspace = [0; 17 * STRIDE];
            load_edges(&mut edges, &self.decoded[channel], x, y, 8);
            edges
        });
        let attempt = |mode: Mode, is_final: bool| {
            let mut work = edges;
            let mut trial = Trial {
                levels: [[0; 16]; 8],
                has_coefficients: [false; 8],
                score: self.lambda * self.costs.bits(chroma_mode_bits(mode)),
            };
            for (channel, work) in work.iter_mut().enumerate() {
                let plane = &self.source[1 + channel];
                let source = &plane.pixels[y * plane.stride + x..];
                let (mut top, mut left) = (top.chroma[channel], left.chroma[channel]);
                predict(work, 8, mode, mb_y > 0, mb_x > 0);
                for i in 0..4 {
                    let (top, left) = (&mut top[i % 2], &mut left[i / 2]);
                    let context = BlockContext {
                        block_type: CHROMA,
                        first: 0,
                        context: usize::from(*top) + usize::from(*left),
                    };
                    let at = block_offset(i, 2);
                    let from = (i / 2 * plane.stride + i % 2) * 4;
                    let coefficients =
                        transform_difference(&work[at..], &source[from..], plane.stride);
                    let levels = self.quantize(&coefficients, self.steps.chroma, context, is_final);
                    trial.score +=
                        self.lambda * self.costs.block(&levels, CHROMA, 0, context.context);
                    let residual = Residual {
                        coefficients: dequantize(&levels, self.steps.chroma),
                        has_ac: levels[1..] != [0; 15],
                    };
                    residual.add_to(&mut work[at..], STRIDE);
                    let has_coefficients = levels != [0; 16];
                    *top = has_coefficients;
                    *left = has_coefficients;
                    trial.levels[4 * channel + i] = levels;
                    trial.has_coefficients[4 * channel + i] = has_coefficients;
                }
                trial.score += squared_error(&work[block_offset(0, 2)..], source, plane.stride, 8);
            }
            (mode, trial, work)
        };
        let modes: &[Mode] = if self.allowed == AllowedModes::OnlyAverage {
            &[Mode::Dc]
        } else {
            &Mode::ALL
        };
        let mut best = attempt(modes[0], false);
        for &mode in &modes[1..] {
            let next = attempt(mode, false);
            if next.1.score < best.1.score {
                best = next;
            }
        }
        if self.settings.optimize_final_levels && !self.settings.optimize_all_levels {
            best = attempt(best.0, true);
        }
        let (mode, trial, pixels) = best;
        for (i, (levels, has_coefficients)) in trial
            .levels
            .into_iter()
            .zip(trial.has_coefficients)
            .enumerate()
        {
            let top = &mut top.chroma[i / 4][i % 2];
            let left = &mut left.chroma[i / 4][i % 4 / 2];
            self.push_block(levels, has_coefficients, (CHROMA, 0), top, left);
        }
        for (channel, pixels) in pixels.iter().enumerate() {
            store_block(pixels, &mut self.decoded[1 + channel], x, y, 8);
        }
        mode
    }
}

/// Finds the best probabilities for the coded blocks, counting what it takes to change them.
fn fit_probabilities(blocks: &[CodedBlock]) -> CoefficientProbabilities {
    let mut counts = [[[[[0u32; 2]; 11]; 3]; 8]; 4];
    for block in blocks {
        let BlockContext {
            block_type,
            first,
            context,
        } = block.context;
        visit_bits(&block.levels, first, context, |bit| {
            if let TokenBit::Modelled {
                place: [band, context, node],
                bit,
            } = bit
            {
                counts[block_type][band][context][node][usize::from(bit)] += 1;
            }
        });
    }
    let bits = |p: u8| 8.0 - f32::from(p).log2();
    let one_bits = |p: u8| 8.0 - (256.0 - f32::from(p)).log2();
    let mut probabilities = DEFAULT_COEFFICIENTS;
    for t in 0..4 {
        for b in 0..8 {
            for c in 0..3 {
                for n in 0..11 {
                    let [zeros, ones] = counts[t][b][c][n];
                    if zeros + ones == 0 {
                        continue;
                    }
                    let (zeros, ones) = (zeros as f32, ones as f32);
                    let old = probabilities[t][b][c][n];
                    let fitted = (256.0 * zeros / (zeros + ones)).round().clamp(1.0, 255.0) as u8;
                    let cost = |p: u8| zeros * bits(p) + ones * one_bits(p);
                    let update = COEFFICIENT_UPDATES[t][b][c][n];
                    if cost(fitted) + 8.0 + one_bits(update) < cost(old) + bits(update) {
                        probabilities[t][b][c][n] = fitted;
                    }
                }
            }
        }
    }
    probabilities
}

/// Writes the first partition: the compressed header and the modes.
fn write_modes(
    macroblocks: &[CodedMacroblock],
    mbs_wide: usize,
    probabilities: &CoefficientProbabilities,
    quantizer: i32,
    filter_level: i32,
) -> Vec<u8> {
    let mut out = BoolWriter::new();
    // The standard color space, and clamping is needed.
    out.write_number(0, 2);
    // No segments.
    out.write_flag(false);
    // The normal filter without sharpness or adjustments.
    out.write_flag(false);
    out.write_number(filter_level as u32, 6);
    out.write_number(0, 3);
    out.write_flag(false);
    // One partition of coefficients.
    out.write_number(0, 2);
    out.write_number(quantizer as u32, 7);
    // No adjustments to the quantizer, and nothing to keep for a next frame.
    out.write_number(0, 5);
    out.write_flag(false);
    let new = probabilities.as_flattened().as_flattened().as_flattened();
    let old = DEFAULT_COEFFICIENTS.as_flattened().as_flattened();
    let updates = COEFFICIENT_UPDATES.as_flattened().as_flattened();
    for ((&new, &old), &update) in new
        .iter()
        .zip(old.as_flattened())
        .zip(updates.as_flattened())
    {
        out.write(new != old, update);
        if new != old {
            out.write_number(new.into(), 8);
        }
    }

    let empty = macroblocks.iter().filter(|m| m.blocks == 0).count();
    let filled = macroblocks.len() - empty;
    let skip_probability = (256 * filled / macroblocks.len()).clamp(1, 255) as u8;
    out.write_flag(empty > 0);
    if empty > 0 {
        out.write_number(skip_probability.into(), 8);
    }

    let mut top_modes = vec![[BlockMode::Dc; 4]; mbs_wide];
    for row in macroblocks.chunks_exact(mbs_wide) {
        let mut left = [BlockMode::Dc; 4];
        for (macroblock, top) in row.iter().zip(&mut top_modes) {
            if empty > 0 {
                out.write(macroblock.blocks == 0, skip_probability);
            }
            match &macroblock.luma {
                LumaMode::Whole(mode) => {
                    out.write(true, 145);
                    for (bit, probability) in luma_mode_bits(*mode) {
                        out.write(bit, probability);
                    }
                    *top = [(*mode).into(); 4];
                    left = *top;
                }
                LumaMode::Blocks(modes) => {
                    out.write(false, 145);
                    for (i, &mode) in modes.iter().enumerate() {
                        let (top, left) = (&mut top[i % 4], &mut left[i / 4]);
                        let probabilities = &BLOCK_MODES[*top as usize][*left as usize];
                        for &(node, bit) in block_mode_path(mode) {
                            out.write(bit, probabilities[node]);
                        }
                        *top = mode;
                        *left = mode;
                    }
                }
            }
            for &(bit, probability) in chroma_mode_bits(macroblock.chroma) {
                out.write(bit, probability);
            }
        }
    }
    out.finish()
}

fn write_coefficients(blocks: &[CodedBlock], probabilities: &CoefficientProbabilities) -> Vec<u8> {
    let mut out = BoolWriter::new();
    for block in blocks {
        let BlockContext {
            block_type,
            first,
            context,
        } = block.context;
        let table = &probabilities[block_type];
        visit_bits(&block.levels, first, context, |bit| match bit {
            TokenBit::Modelled {
                place: [band, context, node],
                bit,
            } => out.write(bit, table[band][context][node]),
            TokenBit::Fixed { probability, bit } => out.write(bit, probability),
        });
    }
    out.finish()
}

/// Finds the filter level that brings the decoded picture closest to the source.
fn choose_filter_level(pass: &Pass, guess: i32) -> i32 {
    let error = |level: i32| -> u64 {
        let mut planes = [0, 1, 2].map(|i: usize| Plane {
            pixels: pass.decoded[i].pixels.clone(),
            stride: pass.decoded[i].stride,
        });
        if level > 0 {
            apply_filter(&mut planes, pass.mbs_wide, false, strengths(pass, level));
        }
        let pairs = planes.iter().zip(pass.source);
        pairs
            .flat_map(|(a, b)| a.pixels.chunks(1024).zip(b.pixels.chunks(1024)))
            .map(|(a, b)| {
                let squares = a
                    .iter()
                    .zip(b)
                    .map(|(&a, &b)| u32::from(a.abs_diff(b)).pow(2));
                u64::from(squares.sum::<u32>())
            })
            .sum()
    };
    let mut best = (error(guess), guess);
    let mut step = 8;
    while step > 0 {
        let center = best.1;
        for level in [center - step, center + step] {
            if (0..=63).contains(&level) {
                best = best.min((error(level), level));
            }
        }
        if best.1 == center {
            step /= 2;
        }
    }
    best.1
}

fn strengths<'a>(pass: &'a Pass, level: i32) -> impl Iterator<Item = Strength> + 'a {
    let header = FilterHeader {
        is_simple: false,
        level,
        sharpness: 0,
        adjustments: [0; 2],
    };
    pass.macroblocks.iter().map(move |m| {
        let mut strength = header.strength(level, matches!(m.luma, LumaMode::Blocks(_)));
        strength.inner_edges |= m.blocks > 0;
        strength
    })
}

/// Encodes planes with sides that are whole macroblocks.
///
/// Returns `None` if the picture is so large that its modes do not fit in the format.
pub fn encode_frame(
    source: &[Plane; 3],
    width: u32,
    height: u32,
    quality: f32,
    effort: Effort,
) -> Option<Vec<u8>> {
    let settings = Settings::new(effort);
    let quantizer = quantizer_index(quality);
    [
        AllowedModes::All,
        AllowedModes::WholeBlocks,
        AllowedModes::OnlyAverage,
    ]
    .into_iter()
    .find_map(|allowed| encode_with(source, width, height, quantizer, settings, allowed))
    .map(|encoded| encoded.data)
}

/// A finished frame, with what a decoder makes of it.
struct Encoded<'a> {
    data: Vec<u8>,
    #[cfg_attr(not(test), allow(dead_code))]
    pass: Pass<'a>,
    #[cfg_attr(not(test), allow(dead_code))]
    filter_level: i32,
}

fn encode_with(
    source: &[Plane; 3],
    width: u32,
    height: u32,
    quantizer: i32,
    settings: Settings,
    allowed: AllowedModes,
) -> Option<Encoded<'_>> {
    let mbs_wide = source[0].stride / 16;
    let mut probabilities = DEFAULT_COEFFICIENTS;
    let mut passes = 0;
    let pass = loop {
        let steps = Steps::new(quantizer, [0; 5]);
        // Found by trying values on photos, like the factor in `Pass::quantize`.
        let lambda = 0.02 * (steps.luma[1] * steps.luma[1]) as f32;
        let mut pass = Pass {
            source,
            mbs_wide,
            mbs_high: source[0].pixels.len() / source[0].stride / 16,
            settings,
            allowed,
            steps,
            costs: Costs::new(&probabilities),
            lambda,
            decoded: [0, 1, 2].map(|i: usize| Plane {
                pixels: vec![0; source[i].pixels.len()],
                stride: source[i].stride,
            }),
            macroblocks: Vec::new(),
            blocks: Vec::new(),
        };
        pass.run();
        probabilities = fit_probabilities(&pass.blocks);
        passes += 1;
        if passes == settings.passes {
            break pass;
        }
    };

    let guess = quantizer / 3;
    let filter_level = if settings.search_filter {
        choose_filter_level(&pass, guess)
    } else {
        guess
    };
    let modes = write_modes(
        &pass.macroblocks,
        mbs_wide,
        &probabilities,
        quantizer,
        filter_level,
    );
    if modes.len() >= FIRST_PARTITION_LIMIT {
        return None;
    }
    // A key frame of version 0 that is shown.
    let tag = (modes.len() as u32) << 5 | 1 << 4;
    let mut out = tag.to_le_bytes()[..3].to_vec();
    out.extend_from_slice(&START_CODE);
    out.extend_from_slice(&(width as u16).to_le_bytes());
    out.extend_from_slice(&(height as u16).to_le_bytes());
    out.extend_from_slice(&modes);
    out.extend_from_slice(&write_coefficients(&pass.blocks, &probabilities));
    Some(Encoded {
        data: out,
        pass,
        filter_level,
    })
}

#[cfg(test)]
mod tests {
    use super::super::decode_frame;
    use super::*;

    /// Waves with noise, sharp edges and flat areas.
    fn test_planes(mbs_wide: usize, mbs_high: usize) -> [Plane; 3] {
        let mut noise = 1u32;
        [16, 8, 8].map(|size| {
            let stride = mbs_wide * size;
            let pixel = |i: usize| {
                let (x, y) = (i % stride, i / stride);
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let wave = 60.0 * (x as f32 / 7.0).sin() + 50.0 * (y as f32 / 11.0).cos();
                match (x * 4 / stride, y / size % 3) {
                    (0, _) => 77,
                    (1, 0) => (noise >> 24) as u8,
                    (2, _) if (x / 5 + y / 3) % 2 == 0 => 230,
                    _ => (125.0 + wave + (noise >> 28) as f32) as u8,
                }
            };
            Plane {
                pixels: (0..stride * mbs_high * size).map(pixel).collect(),
                stride,
            }
        })
    }

    #[test]
    fn decoder_gets_the_expected_pixels() {
        let source = test_planes(9, 7);
        for effort in [Effort::Fast, Effort::Default, Effort::Best] {
            for quantizer in [0, 5, 40, 90, 127] {
                for allowed in [
                    AllowedModes::All,
                    AllowedModes::WholeBlocks,
                    AllowedModes::OnlyAverage,
                ] {
                    let settings = Settings::new(effort);
                    let encoded =
                        encode_with(&source, 140, 100, quantizer, settings, allowed).unwrap();
                    let Encoded {
                        data,
                        pass,
                        filter_level,
                    } = encoded;
                    let strengths: Vec<_> = strengths(&pass, filter_level).collect();
                    let mut expected = pass.decoded;
                    if filter_level > 0 {
                        apply_filter(&mut expected, 9, false, strengths);
                    }
                    let decoded = decode_frame(&data).unwrap();
                    for (a, b) in decoded.iter().zip(&expected) {
                        assert!(a.pixels == b.pixels, "{effort:?} {quantizer}");
                    }
                }
            }
        }
    }
}

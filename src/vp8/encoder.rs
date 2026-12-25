//! Encoding a picture as a VP8 key frame.

use super::bool_writer::BoolWriter;
use super::costs::{
    block_mode_path, chroma_mode_bits, dequantize, luma_mode_bits, visit_bits, BlockContext,
    BlockType, Costs, Levels, TokenBit,
};
use super::dct::{forward_wht, inverse_wht, Block};
use super::lanes::{
    self, block_of, quantize_batch, transform_differences, Batch, Pixels, Scale, LANES,
};
use super::perception::{chroma_weights, luma_weights, measure, Segments, Visibility};
use super::predict::{predict, predict_all, store_pixels, BlockMode, Mode, Workspace, STRIDE};
use super::quantize::{quantize_best, quantize_simply};
use super::tables::{
    CoefficientProbabilities, BLOCK_MODES, COEFFICIENT_UPDATES, DEFAULT_COEFFICIENTS,
};
use super::{
    block_offset, load_edges, load_top_right, store_block, LumaMode, Neighbours, Plane, Residual,
    Steps, AC_STEPS, START_CODE,
};
use crate::yuv::compensate_luma;
use crate::Effort;

/// The compressed header and the modes have to fit in fewer bytes than this.
const FIRST_PARTITION_LIMIT: usize = 1 << 19;

/// What to add to the quantizer for some kinds of coefficients, in the order of [`Steps::new`].
///
/// Errors in the average of a block show more than others, and those in fine color details less.
const STEP_ADJUSTMENTS: [i32; 5] = [-2, 0, 0, -1, 4];

/// Keeps the filter away from edges that are already sharp.
const SHARPNESS: u8 = 3;

/// How much the error of a prediction counts while it is not known how much of it will be coded.
/// An error that stays counts as 1.
const MISSING: f32 = 0.8;

/// How the rounding error in the average of a chroma block is shared between the next ones: the
/// block below and the one to the right.
const SHARE_BELOW: f32 = 7.0 / 15.0;
const SHARE_RIGHT: f32 = 8.0 / 15.0;

/// What each [`Effort`] stands for.
#[derive(Clone, Copy)]
struct Settings {
    /// How often to encode the picture, each time with probabilities from the time before.
    passes: usize,
    /// How many of the ten modes to try out fully for each 4x4 block of luma.
    block_modes: usize,
    /// How many of the four modes to try out fully for the chroma of a macroblock.
    chroma_modes: usize,
    /// Whether to weigh errors against bits for the levels of the chosen modes.
    optimize_final_levels: bool,
    /// Whether to do that while choosing the modes as well.
    optimize_all_levels: bool,
}

impl Settings {
    fn new(effort: Effort) -> Self {
        match effort {
            Effort::Fast => Settings {
                passes: 1,
                block_modes: 2,
                chroma_modes: 2,
                optimize_final_levels: false,
                optimize_all_levels: false,
            },
            Effort::Default => Settings {
                passes: 2,
                block_modes: 7,
                chroma_modes: 2,
                optimize_final_levels: true,
                optimize_all_levels: false,
            },
            Effort::Best => Settings {
                passes: 3,
                block_modes: 10,
                chroma_modes: 4,
                optimize_final_levels: true,
                optimize_all_levels: true,
            },
        }
    }
}

impl Settings {
    /// Whether the levels of a chosen mode differ from those while it was tried out.
    fn improves_final_levels(&self) -> bool {
        self.optimize_final_levels && !self.optimize_all_levels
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

impl CodedBlock {
    /// Adds a block next to others, for which `top` and `left` tell if they have coefficients.
    fn new(
        levels: Block,
        has_coefficients: bool,
        block_type: BlockType,
        (top, left): (&mut bool, &mut bool),
    ) -> Self {
        let context = BlockContext::new(block_type, *top, *left);
        *top = has_coefficients;
        *left = has_coefficients;
        CodedBlock { levels, context }
    }
}

/// The choices made for a macroblock.
struct CodedMacroblock {
    luma: LumaMode,
    chroma: Mode,
    /// How many of the coded blocks belong to it. Zero if all of its levels are zero.
    blocks: usize,
}

/// What rounding took away from the averages of the chroma blocks along an edge, for U and V.
///
/// The next blocks make up for it. Without that, a tint weaker than one step would be lost, as all
/// blocks round it the same way.
type Leftovers = [[f32; 2]; 2];

/// The coded chroma of a macroblock.
struct CodedChroma {
    mode: Mode,
    blocks: [CodedBlock; 8],
}

/// The levels of a block and what the decoder makes of them.
struct QuantizedBlock {
    levels: Levels,
    residual: Residual,
}

impl QuantizedBlock {
    fn new(levels: Levels, scale: &Scale) -> Self {
        QuantizedBlock {
            levels,
            residual: Residual {
                coefficients: dequantize(&levels, scale.steps),
                has_ac: levels.end > 1,
            },
        }
    }
}

/// A way to code a part of a macroblock.
struct Trial<const BLOCKS: usize> {
    levels: [Block; BLOCKS],
    has_coefficients: [bool; BLOCKS],
    /// How visible the errors are, plus the bits at their exchange rate.
    score: f32,
}

/// How visible it is that coefficients change to these, not counting those before `first`.
#[inline]
fn visible_error(from: &Block, to: &Block, weights: &[f32; 16], first: usize) -> f32 {
    let mut sum = 0.0;
    for i in first..16 {
        let error = f32::from(from[i]) - f32::from(to[i]);
        sum += weights[i] * error * error;
    }
    sum
}

/// The sum of the squared differences between the source and the block that starts at `at`.
#[inline]
fn squared_error<const SIZE: usize>(
    work: &Workspace,
    at: usize,
    source: &[u8],
    source_stride: usize,
) -> f32 {
    let mut sum = 0;
    for y in 0..SIZE {
        let predicted = &work[at + y * STRIDE..][..SIZE];
        let wanted = &source[y * source_stride..][..SIZE];
        for x in 0..SIZE {
            sum += (i32::from(predicted[x]) - i32::from(wanted[x])).pow(2);
        }
    }
    sum as f32
}

/// The 4x4 block at the start of these pixels.
#[inline]
fn load_block(pixels: &[u8], stride: usize) -> Pixels {
    let mut block = [0; 16];
    for (y, row) in block.chunks_exact_mut(4).enumerate() {
        row.copy_from_slice(&pixels[y * stride..][..4]);
    }
    block
}

/// The coefficients of what the predictions of some 4x4 blocks leave of the source.
///
/// `at` gives the place of each block in the prediction, and that in the source.
fn transform_blocks(
    at: impl Fn(usize) -> (usize, usize),
    work: &Workspace,
    source: &[u8],
    stride: usize,
) -> [Block; 16] {
    let mut coefficients = [[0; 16]; 16];
    for (batch, out) in coefficients.chunks_exact_mut(LANES).enumerate() {
        let places = std::array::from_fn(|lane| at(batch * LANES + lane));
        let sources = places.map(|(_, from)| load_block(&source[from..], stride));
        let predicted = places.map(|(at, _)| load_block(&work[at..], STRIDE));
        let transformed = transform_differences(&sources, &predicted);
        for (lane, out) in out.iter_mut().enumerate() {
            *out = block_of(&transformed, lane);
        }
    }
    coefficients
}

/// How precisely to code each macroblock.
struct Plan {
    visibility: Vec<Visibility>,
    /// The step size that suits each macroblock. That of its segment is the closest one there is.
    wanted_steps: Vec<f32>,
    segments: Segments,
    /// The steps of each segment.
    steps: Vec<Steps>,
}

impl Plan {
    fn new(source: &[Plane; 3], quantizer: i32, allowed: AllowedModes) -> Self {
        let visibility = measure(source);
        // The map of the segments takes up space, so each of them needs some macroblocks to pay off.
        let segment_count = match allowed {
            AllowedModes::OnlyAverage => 1,
            _ => (1 + visibility.len() / 64).min(4),
        };
        let usual = f32::from(AC_STEPS[quantizer as usize]);
        // With a threshold of 1.5 for the usual step, the same quality number gives pictures that
        // look about as good as those from libwebp.
        let wanted_steps: Vec<f32> = visibility
            .iter()
            .map(|v| (usual * (v.threshold / 1.5).powf(1.2)).clamp(4.0, 284.0))
            .collect();
        let segments = Segments::new(&wanted_steps, segment_count);
        let steps = segments.quantizers.iter();
        Plan {
            steps: steps.map(|&q| Steps::new(q, STEP_ADJUSTMENTS)).collect(),
            visibility,
            wanted_steps,
            segments,
        }
    }
}

/// A macroblock that is being coded.
struct Current<'a> {
    mb_x: usize,
    mb_y: usize,
    steps: &'a Steps,
    visibility: &'a Visibility,
    /// How visible an error has to be to spend a bit on it.
    lambda: f32,
}

/// How to turn the luma of a macroblock into levels.
struct LumaScales {
    blocks: [Scale; 16],
    /// For the first coefficients of the blocks, after a transform of their own.
    dc: Scale,
}

impl LumaScales {
    fn new(current: &Current) -> Self {
        let &Current { steps, lambda, .. } = current;
        let (blocks, dc) = luma_weights(current.visibility);
        LumaScales {
            blocks: blocks.map(|weights| Scale::new(steps.luma, weights, lambda)),
            dc: Scale::new(steps.luma_dc, dc, lambda),
        }
    }
}

/// Codes the picture once with fixed probabilities.
struct Pass<'a> {
    source: &'a [Plane; 3],
    plan: &'a Plan,
    /// The luma to aim for, if it is not that of the source.
    luma: Option<Plane>,
    mbs_wide: usize,
    mbs_high: usize,
    settings: Settings,
    allowed: AllowedModes,
    costs: Costs,
    decoded: [Plane; 3],
    macroblocks: Vec<CodedMacroblock>,
    blocks: Vec<CodedBlock>,
}

impl<'a> Pass<'a> {
    /// Codes all of the chroma first. In the last pass, luma then makes up for the errors in it.
    fn run(&mut self, is_last: bool) {
        let chroma = self.code_chroma();
        if is_last {
            self.luma = Some(compensate_luma(self.source, &self.decoded));
        }
        self.code_luma(chroma);
    }

    /// Looks up how to code a macroblock.
    fn enter(&self, mb_x: usize, mb_y: usize) -> Current<'a> {
        let index = mb_y * self.mbs_wide + mb_x;
        let step = self.plan.wanted_steps[index];
        Current {
            mb_x,
            mb_y,
            steps: &self.plan.steps[usize::from(self.plan.segments.map[index])],
            visibility: &self.plan.visibility[index],
            // Found by trying values, like the other numbers here.
            lambda: 0.0126 * step * step,
        }
    }

    /// The luma that the decoder should get.
    fn wanted_luma(&self) -> &Plane {
        self.luma.as_ref().unwrap_or(&self.source[0])
    }

    fn code_chroma(&mut self) -> Vec<CodedChroma> {
        let mut coded = Vec::with_capacity(self.mbs_wide * self.mbs_high);
        let mut top = vec![(Neighbours::default(), Leftovers::default()); self.mbs_wide];
        for mb_y in 0..self.mbs_high {
            let mut left = Default::default();
            for (mb_x, top) in top.iter_mut().enumerate() {
                let current = self.enter(mb_x, mb_y);
                coded.push(self.code_chroma_blocks(&current, top, &mut left));
            }
        }
        coded
    }

    fn code_luma(&mut self, chroma: Vec<CodedChroma>) {
        // At most 25 for each macroblock.
        self.blocks.reserve_exact(25 * chroma.len());
        let mut chroma = chroma.into_iter();
        let mut top_modes = vec![[BlockMode::Dc; 4]; self.mbs_wide];
        let mut top = vec![Neighbours::default(); self.mbs_wide];
        for mb_y in 0..self.mbs_high {
            let mut left_modes = [BlockMode::Dc; 4];
            let mut left = Neighbours::default();
            for (mb_x, chroma) in (0..self.mbs_wide).zip(&mut chroma) {
                let first_block = self.blocks.len();
                let current = self.enter(mb_x, mb_y);
                let luma = self.code_luma_blocks(
                    &current,
                    (&mut top_modes[mb_x], &mut left_modes),
                    (&mut top[mb_x], &mut left),
                );
                self.blocks.extend(chroma.blocks);
                let coded = &self.blocks[first_block..];
                if coded.iter().all(|b| b.levels == [0; 16]) {
                    // It is marked as empty, which changes the neighbours just as the zeros did.
                    self.blocks.truncate(first_block);
                }
                self.macroblocks.push(CodedMacroblock {
                    luma,
                    chroma: chroma.mode,
                    blocks: self.blocks.len() - first_block,
                });
            }
        }
    }

    fn code_luma_blocks(
        &mut self,
        current: &Current,
        (top_modes, left_modes): (&mut [BlockMode; 4], &mut [BlockMode; 4]),
        (top, left): (&mut Neighbours, &mut Neighbours),
    ) -> LumaMode {
        let (x, y) = (current.mb_x * 16, current.mb_y * 16);
        let mut edges: Workspace = [0; 17 * STRIDE];
        load_edges::<16>(&mut edges, &self.decoded[0], x, y);
        load_top_right(&mut edges, &self.decoded[0], x, y);
        let scales = LumaScales::new(current);

        let (whole_mode, whole, whole_pixels) =
            self.code_whole(current, &scales, &edges, (top, left));
        let blocks = if self.allowed == AllowedModes::All {
            self.try_blocks(
                current,
                &scales,
                &edges,
                (top_modes, left_modes),
                (top, left),
                whole.score,
            )
        } else {
            None
        };
        if let Some((modes, trial, pixels)) = blocks {
            let coded = trial.levels.into_iter().zip(trial.has_coefficients);
            for (i, (levels, has_coefficients)) in coded.enumerate() {
                let sides = (&mut top.luma[i % 4], &mut left.luma[i / 4]);
                let block = CodedBlock::new(levels, has_coefficients, BlockType::Luma, sides);
                self.blocks.push(block);
            }
            for i in 0..4 {
                top_modes[i] = modes[12 + i];
                left_modes[i] = modes[4 * i + 3];
            }
            store_block::<16>(&pixels, &mut self.decoded[0], x, y);
            LumaMode::Blocks(modes)
        } else {
            *top_modes = [whole_mode.into(); 4];
            *left_modes = [whole_mode.into(); 4];
            let coded = whole.levels.into_iter().zip(whole.has_coefficients);
            for (i, (levels, has_coefficients)) in coded.enumerate() {
                let (block_type, sides) = match i.checked_sub(1) {
                    None => (BlockType::LumaDc, (&mut top.luma_dc, &mut left.luma_dc)),
                    Some(i) => (
                        BlockType::LumaWithoutDc,
                        (&mut top.luma[i % 4], &mut left.luma[i / 4]),
                    ),
                };
                let block = CodedBlock::new(levels, has_coefficients, block_type, sides);
                self.blocks.push(block);
            }
            store_block::<16>(&whole_pixels, &mut self.decoded[0], x, y);
            LumaMode::Whole(whole_mode)
        }
    }

    fn quantize(
        &self,
        coefficients: &Block,
        scale: &Scale,
        lambda: f32,
        block: BlockContext,
        is_final: bool,
    ) -> Levels {
        if self.settings.optimize_all_levels || (is_final && self.settings.optimize_final_levels) {
            // Dropping coefficients blurs, so bits count less here than between modes.
            quantize_best(coefficients, scale, &self.costs, 0.6 * lambda, block)
        } else {
            quantize_simply(coefficients, scale, block.first())
        }
    }

    /// Codes the luma with the best prediction as a whole.
    fn code_whole(
        &self,
        current: &Current,
        scales: &LumaScales,
        edges: &Workspace,
        (top, left): (&Neighbours, &Neighbours),
    ) -> (Mode, Trial<17>, Workspace) {
        let lambda = current.lambda;
        let plane = self.wanted_luma();
        let source = &plane.pixels[(current.mb_y * plane.stride + current.mb_x) * 16..];
        // The closest prediction is nearly always the best one, so only that one is coded.
        let mut best = (f32::INFINITY, Mode::Dc, *edges);
        for &mode in self.whole_modes() {
            let mut work = *edges;
            predict::<16>(&mut work, mode, current.mb_y > 0, current.mb_x > 0);
            let missing = squared_error::<16>(&work, block_offset(0, 4), source, plane.stride);
            // About the usual weight of an error that will mostly be coded.
            let score = 0.25 * missing + lambda * self.costs.bits(&luma_mode_bits(mode));
            if score < best.0 {
                best = (score, mode, work);
            }
        }
        let (_, mode, mut work) = best;
        let mut trial = Trial {
            levels: [[0; 16]; 17],
            has_coefficients: [false; 17],
            score: 0.0,
        };
        let place = |i: usize| (block_offset(i, 4), (i / 4 * plane.stride + i % 4) * 4);
        let coefficients = transform_blocks(place, &work, source, plane.stride);
        let context = BlockContext::new(BlockType::LumaDc, top.luma_dc, left.luma_dc);
        let second = forward_wht(&coefficients.map(|c| c[0]));
        let levels = self.quantize(&second, &scales.dc, lambda, context, true);
        let mut bits = self.costs.bits(&luma_mode_bits(mode)) + self.costs.bits(&[(true, 145)]);
        bits += self.costs.block(&levels, context);
        let decoded = dequantize(&levels, scales.dc.steps);
        let mut error = visible_error(&second, &decoded, &scales.dc.weights, 0);
        let first_coefficients = inverse_wht(&decoded);
        trial.has_coefficients[0] = levels.end > 0;
        trial.levels[0] = levels.levels;

        let (mut top, mut left) = (top.luma, left.luma);
        for (i, coefficients) in coefficients.iter().enumerate() {
            let (top, left) = (&mut top[i % 4], &mut left[i / 4]);
            let context = BlockContext::new(BlockType::LumaWithoutDc, *top, *left);
            let scale = &scales.blocks[i];
            let levels = self.quantize(coefficients, scale, lambda, context, true);
            bits += self.costs.block(&levels, context);
            let has_ac = levels.end > 1;
            let mut decoded = dequantize(&levels, scale.steps);
            error += visible_error(coefficients, &decoded, &scale.weights, 1);
            decoded[0] = first_coefficients[i];
            let residual = Residual {
                coefficients: decoded,
                has_ac,
            };
            residual.add_to(&mut work, block_offset(i, 4));
            *top = has_ac;
            *left = has_ac;
            trial.levels[i + 1] = levels.levels;
            trial.has_coefficients[i + 1] = has_ac;
        }
        trial.score = error + lambda * bits;
        (mode, trial, work)
    }

    /// The modes for the luma as a whole and for chroma.
    fn whole_modes(&self) -> &'static [Mode] {
        match self.allowed {
            AllowedModes::OnlyAverage => &[Mode::Dc],
            _ => &Mode::ALL,
        }
    }

    /// Finds the best way to predict each 4x4 block of the luma.
    ///
    /// Gives up as soon as the score is not below `limit`.
    fn try_blocks(
        &self,
        current: &Current,
        scales: &LumaScales,
        edges: &Workspace,
        (top_modes, left_modes): (&[BlockMode; 4], &[BlockMode; 4]),
        (top, left): (&Neighbours, &Neighbours),
        limit: f32,
    ) -> Option<([BlockMode; 16], Trial<16>, Workspace)> {
        let lambda = current.lambda;
        let plane = self.wanted_luma();
        let source = &plane.pixels[(current.mb_y * plane.stride + current.mb_x) * 16..];
        let mut work = *edges;
        let mut modes = [BlockMode::Dc; 16];
        let mut trial = Trial {
            levels: [[0; 16]; 16],
            has_coefficients: [false; 16],
            score: lambda * self.costs.bits(&[(false, 145)]),
        };
        let (mut top_modes, mut left_modes) = (*top_modes, *left_modes);
        let (mut top, mut left) = (top.luma, left.luma);
        for (i, chosen_mode) in modes.iter_mut().enumerate() {
            let (column, row) = (i % 4, i / 4);
            let at = block_offset(i, 4);
            let source = &source[(row * plane.stride + column) * 4..];
            let scale = &scales.blocks[i];
            let mode_costs = self.costs.block_mode(top_modes[column], left_modes[row]);
            let context = BlockContext::new(BlockType::Luma, top[column], left[row]);
            let wanted = load_block(source, plane.stride);
            let predictions = predict_all(&work, at);
            // Modes that are cheap and whose prediction alone is close are the most promising.
            let mut order = BlockMode::ALL.map(|mode| (0.0, mode));
            if self.settings.block_modes < order.len() {
                for ((score, mode), prediction) in order.iter_mut().zip(&predictions) {
                    let missing = lanes::squared_error(prediction, &wanted) as f32;
                    *score =
                        MISSING * scale.weights[0] * missing + lambda * mode_costs[*mode as usize];
                }
                order.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            let (mode, block, score) = self.choose_block_mode(
                &order,
                (&wanted, &predictions),
                mode_costs,
                scale,
                lambda,
                context,
            );
            store_pixels(&mut work, at, &predictions[mode as usize]);
            block.residual.add_to(&mut work, at);
            trial.score += score;
            if trial.score >= limit {
                return None;
            }
            let levels = block.levels;
            let has_coefficients = levels.end > 0;
            *chosen_mode = mode;
            trial.levels[i] = levels.levels;
            trial.has_coefficients[i] = has_coefficients;
            (top_modes[column], left_modes[row]) = (mode, mode);
            (top[column], left[row]) = (has_coefficients, has_coefficients);
        }
        Some((modes, trial, work))
    }

    /// Tries out the most promising modes for a 4x4 block of luma, the first ones in `order`.
    ///
    /// Returns the best one, how it is coded then, and the score.
    fn choose_block_mode(
        &self,
        order: &[(f32, BlockMode)],
        (wanted, predictions): (&Pixels, &[Pixels; 10]),
        mode_costs: &[f32; 10],
        scale: &Scale,
        lambda: f32,
        context: BlockContext,
    ) -> (BlockMode, QuantizedBlock, f32) {
        let quantize = |missing: &Block, is_final: bool| {
            let levels = self.quantize(missing, scale, lambda, context, is_final);
            QuantizedBlock::new(levels, scale)
        };
        let mut best = (f32::INFINITY, BlockMode::Dc);
        let mut best_missing = [0; 16];
        let mut best_block = None;
        for modes in order[..self.settings.block_modes].chunks(LANES) {
            let mut predicted = [[0; 16]; LANES];
            for (predicted, (_, mode)) in predicted.iter_mut().zip(modes) {
                *predicted = predictions[*mode as usize];
            }
            let missing = transform_differences(&[*wanted; LANES], &predicted);
            let quantized =
                (!self.settings.optimize_all_levels).then(|| quantize_batch(&missing, scale));
            for (lane, &(_, mode)) in modes.iter().enumerate() {
                let mode_bits = mode_costs[mode as usize];
                let (error, levels, block) = match &quantized {
                    Some(quantized) => {
                        let error = quantized.errors[lane];
                        // The coefficients can only add to this.
                        if error + lambda * mode_bits >= best.0 {
                            continue;
                        }
                        (error, quantized.levels(lane, 0), None)
                    }
                    None => {
                        let missing = block_of(&missing, lane);
                        let block = quantize(&missing, false);
                        let error = visible_error(
                            &missing,
                            &block.residual.coefficients,
                            &scale.weights,
                            0,
                        );
                        (error, block.levels, Some(block))
                    }
                };
                let bits = mode_bits + self.costs.block(&levels, context);
                let score = error + lambda * bits;
                if score < best.0 {
                    best = (score, mode);
                    best_missing = block_of(&missing, lane);
                    best_block = Some(block.unwrap_or_else(|| QuantizedBlock::new(levels, scale)));
                }
            }
        }
        let (mut score, mode) = best;
        let block = match best_block {
            Some(block) if !self.settings.improves_final_levels() => block,
            _ => {
                let block = quantize(&best_missing, true);
                let bits = mode_costs[mode as usize] + self.costs.block(&block.levels, context);
                let coefficients = &block.residual.coefficients;
                score =
                    visible_error(&best_missing, coefficients, &scale.weights, 0) + lambda * bits;
                block
            }
        };
        (mode, block, score)
    }

    /// Finds the best way to predict both chroma channels of a macroblock, and codes them.
    fn code_chroma_blocks(
        &mut self,
        current: &Current,
        (top, top_leftovers): &mut (Neighbours, Leftovers),
        (left, left_leftovers): &mut (Neighbours, Leftovers),
    ) -> CodedChroma {
        let &Current {
            mb_x,
            mb_y,
            steps,
            visibility,
            lambda,
        } = current;
        let scales = chroma_weights(visibility).map(|w| Scale::new(steps.chroma, w, lambda));
        let (x, y) = (mb_x * 8, mb_y * 8);
        let edges = [1, 2].map(|channel: usize| {
            let mut edges: Workspace = [0; 17 * STRIDE];
            load_edges::<8>(&mut edges, &self.decoded[channel], x, y);
            edges
        });
        let sources = [1, 2].map(|channel: usize| {
            let plane = &self.source[channel];
            (&plane.pixels[y * plane.stride + x..], plane.stride)
        });
        // The modes with their predictions, and how promising they are.
        let predict = |&mode: &Mode| {
            let mut score = lambda * self.costs.bits(chroma_mode_bits(mode));
            let mut predicted = edges;
            for (channel, work) in predicted.iter_mut().enumerate() {
                let (source, stride) = sources[channel];
                predict::<8>(work, mode, mb_y > 0, mb_x > 0);
                let missing = squared_error::<8>(work, block_offset(0, 2), source, stride);
                score += MISSING * scales[channel].weights[0] * missing;
            }
            (score, mode, predicted)
        };
        let attempt = |mode: Mode, predicted: &[Workspace; 2], missing: &Batch, is_final: bool| {
            let mut work = *predicted;
            let (mut above, mut before) = (*top_leftovers, *left_leftovers);
            let mut trial = Trial {
                levels: [[0; 16]; 8],
                has_coefficients: [false; 8],
                score: lambda * self.costs.bits(chroma_mode_bits(mode)),
            };
            for (channel, work) in work.iter_mut().enumerate() {
                let scale = &scales[channel];
                let (mut top, mut left) = (top.chroma[channel], left.chroma[channel]);
                for i in 0..4 {
                    let (top, left) = (&mut top[i % 2], &mut left[i / 2]);
                    let context = BlockContext::new(BlockType::Chroma, *top, *left);
                    let mut missing = block_of(missing, 4 * channel + i);
                    let above = &mut above[channel][i % 2];
                    let before = &mut before[channel][i / 2];
                    let leftover = SHARE_BELOW * *above + SHARE_RIGHT * *before;
                    missing[0] += (visibility.spread * leftover).round() as i16;
                    let levels = self.quantize(&missing, scale, lambda, context, is_final);
                    let QuantizedBlock { levels, residual } = QuantizedBlock::new(levels, scale);
                    let leftover = f32::from(missing[0]) - f32::from(residual.coefficients[0]);
                    *above = leftover;
                    *before = leftover;
                    let bits = self.costs.block(&levels, context);
                    trial.score += lambda * bits
                        + visible_error(&missing, &residual.coefficients, &scale.weights, 0);
                    residual.add_to(work, block_offset(i, 2));
                    let has_coefficients = levels.end > 0;
                    *top = has_coefficients;
                    *left = has_coefficients;
                    trial.levels[4 * channel + i] = levels.levels;
                    trial.has_coefficients[4 * channel + i] = has_coefficients;
                }
            }
            (mode, trial, work, (above, before))
        };
        let mut candidates: Vec<_> = self.whole_modes().iter().map(predict).collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        candidates.truncate(self.settings.chroma_modes);
        let trials = candidates.iter().map(|(_, mode, predicted)| {
            // The blocks of both channels at once.
            let blocks = std::array::from_fn(|i| {
                let (source, stride) = sources[i / 4];
                load_block(&source[(i % 4 / 2 * stride + i % 2) * 4..], stride)
            });
            let start = std::array::from_fn(|i| {
                load_block(&predicted[i / 4][block_offset(i % 4, 2)..], STRIDE)
            });
            let missing = transform_differences(&blocks, &start);
            (
                attempt(*mode, predicted, &missing, false),
                predicted,
                missing,
            )
        });
        let (mut best, predicted, missing) = trials
            .min_by(|(a, ..), (b, ..)| a.1.score.total_cmp(&b.1.score))
            .unwrap();
        if self.settings.improves_final_levels() {
            best = attempt(best.0, predicted, &missing, true);
        }
        let (mode, trial, pixels, leftovers) = best;
        (*top_leftovers, *left_leftovers) = leftovers;
        for (channel, pixels) in pixels.iter().enumerate() {
            store_block::<8>(pixels, &mut self.decoded[1 + channel], x, y);
        }
        CodedChroma {
            mode,
            blocks: std::array::from_fn(|i| {
                let top = &mut top.chroma[i / 4][i % 2];
                let left = &mut left.chroma[i / 4][i % 4 / 2];
                let (levels, has_coefficients) = (trial.levels[i], trial.has_coefficients[i]);
                CodedBlock::new(levels, has_coefficients, BlockType::Chroma, (top, left))
            }),
        }
    }
}

/// Finds the best probabilities for the coded blocks, counting what it takes to change them.
fn fit_probabilities(blocks: &[CodedBlock]) -> CoefficientProbabilities {
    let mut counts = [[[[[0u32; 2]; 11]; 3]; 8]; 4];
    for block in blocks {
        let counts = &mut counts[block.context.block_type as usize];
        visit_bits(&block.levels, block.context, |bit| {
            if let TokenBit::Modelled {
                place: [band, context, node],
                bit,
            } = bit
            {
                counts[band][context][node][usize::from(bit)] += 1;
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

/// The usual strength of the filter for a quantizer.
fn filter_level(quantizer: i32) -> i32 {
    (quantizer + 5) / 10
}

/// Writes which parts of the picture get which quality. Returns the probabilities for the map.
fn write_segments(out: &mut BoolWriter, segments: &Segments) -> [u8; 3] {
    // The values follow, and so does the map. The values stand on their own.
    out.write_flag(true);
    out.write_flag(true);
    out.write_flag(true);
    let value = |i: usize| segments.quantizers.get(i).copied().unwrap_or(0);
    for i in 0..4 {
        out.write_optional_signed(value(i), 7);
    }
    for i in 0..4 {
        out.write_optional_signed(filter_level(value(i)), 6);
    }
    let mut counts = [0; 4];
    for &segment in &segments.map {
        counts[usize::from(segment)] += 1;
    }
    let [a, b, c, d] = counts;
    [(a + b, c + d), (a, b), (c, d)].map(|(zeros, ones): (usize, usize)| {
        let share = (256 * zeros).checked_div(zeros + ones).unwrap_or(255);
        let probability = share.clamp(1, 255) as u8;
        out.write_flag(probability != 255);
        if probability != 255 {
            out.write_number(probability.into(), 8);
        }
        probability
    })
}

/// Writes the first partition: the compressed header and the modes.
fn write_modes(pass: &Pass, probabilities: &CoefficientProbabilities) -> Vec<u8> {
    let macroblocks = &pass.macroblocks;
    let segments = &pass.plan.segments;
    let mut out = BoolWriter::new();
    // The standard color space, and clamping is needed.
    out.write_number(0, 2);
    let has_segments = segments.quantizers.len() > 1;
    out.write_flag(has_segments);
    let segment_probabilities = has_segments.then(|| write_segments(&mut out, segments));
    // The normal filter without adjustments. Its level is zero if no segment is filtered.
    out.write_flag(false);
    let coarsest = segments.quantizers.iter().max().copied().unwrap_or(0);
    out.write_number(filter_level(coarsest) as u32, 6);
    out.write_number(SHARPNESS.into(), 3);
    out.write_flag(false);
    // One partition of coefficients.
    out.write_number(0, 2);
    out.write_number(segments.quantizers[0] as u32, 7);
    for adjustment in STEP_ADJUSTMENTS {
        out.write_optional_signed(adjustment, 4);
    }
    // Nothing to keep for a next frame.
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

    let mut top_modes = vec![[BlockMode::Dc; 4]; pass.mbs_wide];
    let mut map = segments.map.iter();
    for row in macroblocks.chunks_exact(pass.mbs_wide) {
        let mut left = [BlockMode::Dc; 4];
        for ((macroblock, segment), top) in row.iter().zip(&mut map).zip(&mut top_modes) {
            if let Some([first, low, high]) = segment_probabilities {
                out.write(segment / 2 != 0, first);
                out.write(segment % 2 != 0, if segment / 2 != 0 { high } else { low });
            }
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
        let table = &probabilities[block.context.block_type as usize];
        visit_bits(&block.levels, block.context, |bit| match bit {
            TokenBit::Modelled {
                place: [band, context, node],
                bit,
            } => out.write(bit, table[band][context][node]),
            TokenBit::Fixed { probability, bit } => out.write(bit, probability),
        });
    }
    out.finish()
}

/// Codes the picture as often as the settings say, and returns the last result with the
/// probabilities that suit it.
fn code_picture<'a>(
    source: &'a [Plane; 3],
    plan: &'a Plan,
    settings: Settings,
    allowed: AllowedModes,
) -> (Pass<'a>, CoefficientProbabilities) {
    let mbs_wide = source[0].stride / 16;
    let mut probabilities = DEFAULT_COEFFICIENTS;
    let mut passes = 0;
    loop {
        let mut pass = Pass {
            source,
            plan,
            luma: None,
            mbs_wide,
            mbs_high: source[0].pixels.len() / source[0].stride / 16,
            settings,
            allowed,
            costs: Costs::new(&probabilities),
            decoded: source.each_ref().map(|plane| Plane {
                pixels: vec![0; plane.pixels.len()],
                stride: plane.stride,
            }),
            macroblocks: Vec::new(),
            blocks: Vec::new(),
        };
        passes += 1;
        let is_last = passes == settings.passes;
        pass.run(is_last);
        probabilities = fit_probabilities(&pass.blocks);
        if is_last {
            return (pass, probabilities);
        }
    }
}

/// Puts the frame together. Returns `None` if the modes do not fit in the format.
fn write_frame(
    pass: &Pass,
    probabilities: &CoefficientProbabilities,
    width: u32,
    height: u32,
) -> Option<Vec<u8>> {
    let modes = write_modes(pass, probabilities);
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
    out.extend_from_slice(&write_coefficients(&pass.blocks, probabilities));
    Some(out)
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
    .find_map(|allowed| {
        let plan = Plan::new(source, quantizer, allowed);
        let (pass, probabilities) = code_picture(source, &plan, settings, allowed);
        write_frame(&pass, &probabilities, width, height)
    })
}

#[cfg(test)]
mod tests {
    use super::super::{apply_filter, decode_frame, FilterHeader};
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
        // The larger picture has several segments.
        for (mbs_wide, mbs_high) in [(5, 7), (16, 13)] {
            let source = test_planes(mbs_wide, mbs_high);
            for effort in [Effort::Fast, Effort::Default, Effort::Best] {
                for quantizer in [0, 5, 40, 90, 127] {
                    for allowed in [
                        AllowedModes::All,
                        AllowedModes::WholeBlocks,
                        AllowedModes::OnlyAverage,
                    ] {
                        check_pixels(&source, quantizer, effort, allowed);
                    }
                }
            }
        }
    }

    fn check_pixels(source: &[Plane; 3], quantizer: i32, effort: Effort, allowed: AllowedModes) {
        let plan = Plan::new(source, quantizer, allowed);
        let (pass, probabilities) = code_picture(source, &plan, Settings::new(effort), allowed);
        let (width, height) = (16 * pass.mbs_wide - 3, 16 * pass.mbs_high - 9);
        let data = write_frame(&pass, &probabilities, width as u32, height as u32).unwrap();
        let filter = FilterHeader {
            is_simple: false,
            level: 0,
            sharpness: SHARPNESS,
            adjustments: [0; 2],
        };
        let macroblocks = pass.macroblocks.iter().zip(&plan.segments.map);
        let strengths = macroblocks.map(|(macroblock, &segment)| {
            let level = filter_level(plan.segments.quantizers[usize::from(segment)]);
            let mut strength =
                filter.strength(level, matches!(macroblock.luma, LumaMode::Blocks(_)));
            strength.inner_edges |= macroblock.blocks > 0;
            strength
        });
        let mut expected = pass.decoded;
        apply_filter(&mut expected, pass.mbs_wide, false, strengths);
        let decoded = decode_frame(&data).unwrap();
        for (a, b) in decoded.iter().zip(&expected) {
            assert!(a.pixels == b.pixels, "{effort:?} {quantizer}");
        }
    }
}

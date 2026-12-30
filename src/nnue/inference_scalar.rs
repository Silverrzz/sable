use super::{HEADS, L1, L2, NET, OUTPUT, Q, Q0, accumulator::Perspective, scale_output};

pub(super) const BACKEND_NAME: &str = "scalar";

pub(super) fn accumulate_threats(values: &mut [i16; L1], parent: Option<&[i16; L1]>, adds: &[usize], subs: &[usize]) {
    const BLOCK: usize = 128;
    const { assert!(L1.is_multiple_of(BLOCK)) };
    for (i, block) in values.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
        let mut sums = parent.map_or([0i16; BLOCK], |prev| prev.as_chunks::<BLOCK>().0[i]);
        for &index in adds {
            let weights = &NET.threatw[index].as_chunks::<BLOCK>().0[i];
            for j in 0..BLOCK {
                sums[j] = sums[j].wrapping_add(i16::from(weights[j]));
            }
        }
        for &index in subs {
            let weights = &NET.threatw[index].as_chunks::<BLOCK>().0[i];
            for j in 0..BLOCK {
                sums[j] = sums[j].wrapping_sub(i16::from(weights[j]));
            }
        }
        *block = sums;
    }
}

pub(super) fn feed_forward(
    us: &Perspective,
    them: &Perspective,
    hmc: &[i16; L1],
    bucket: usize,
) -> [i32; HEADS] {
    let mut activations = [0; L1];
    for (values, output) in [us, them].into_iter().zip(activations.chunks_exact_mut(L1 / 2)) {
        let clipped = |i: usize| {
            values.psq[i].wrapping_add(values.threats[i]).wrapping_add(hmc[i]).clamp(0, Q0)
        };
        for (index, activation) in output.iter_mut().enumerate() {
            let left = clipped(index);
            let right = clipped(index + L1 / 2);
            *activation = (i32::from(left) * i32::from(right)) >> 9;
        }
    }

    let mut l1 = NET.l1b[bucket];
    for (inputs, weights) in activations.as_chunks::<4>().0.iter().zip(&NET.l1w[bucket]) {
        if *inputs == [0; 4] {
            continue;
        }
        for (sum, weights) in l1.iter_mut().zip(weights.as_chunks::<4>().0) {
            let dot: i32 = inputs
                .iter()
                .zip(weights)
                .map(|(&input, &weight)| input * i32::from(weight))
                .sum();
            *sum = sum.wrapping_add(dot);
        }
    }

    let mut l2 = NET.l2b[bucket];
    for (index, &raw) in l1[..L2 - 1].iter().enumerate() {
        let shifted = raw >> 2;
        let clipped = shifted.clamp(0, Q.pow(2));
        let squared = shifted.wrapping_mul(shifted).min(Q.pow(4)) >> 12;
        let linear_weights = &NET.l2w[bucket][index];
        let squared_weights = &NET.l2w[bucket][L2 - 1 + index];
        for ((sum, &linear), &quadratic) in l2.iter_mut().zip(linear_weights).zip(squared_weights) {
            *sum = sum
                .wrapping_add(linear.wrapping_mul(clipped))
                .wrapping_add(quadratic.wrapping_mul(squared));
        }
    }

    let activations = l2.map(|value| value.clamp(0, Q.pow(3)));
    std::array::from_fn(|head| {
        let output = activations.iter().zip(&OUTPUT.0[bucket][head]).fold(NET.l3b[bucket][head], |sum, (&value, &weight)| {
            sum.wrapping_add(value.wrapping_mul(weight))
        });
        scale_output(output, l1[L2 - 1])
    })
}

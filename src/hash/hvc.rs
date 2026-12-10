use rand::Rng;

use crate::{pointwise_dot, HVCNTTPoly, HVCPoly, HVC_WIDTH};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HVCHash {
    pub(crate) param_h: [HVCNTTPoly; HVC_WIDTH << 1],
}

impl HVCHash {
    /// The hash with uniformly random parameters drawn from `rng`.
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        Self::from_polys(std::array::from_fn(|_| HVCPoly::rand_poly(rng)))
    }

    /// The hash with the given parameters, which should be uniformly random,
    /// e.g., derived from a public seed.
    pub fn from_polys(param_h: [HVCPoly; HVC_WIDTH << 1]) -> Self {
        Self {
            param_h: param_h.map(HVCNTTPoly::from),
        }
    }

    /// Hash function.
    /// Cost: 2*SMALL_MODULUS_BITS NTT and 1 INV_NTT.
    pub fn hash(&self, inputs: &[HVCPoly]) -> HVCPoly {
        // TODO: check the cost for fixed bases
        // may be faster than NTT
        assert_eq!(inputs.len(), HVC_WIDTH << 1);
        assert_eq!(self.param_h.len(), HVC_WIDTH << 1);

        let inputs_ntt: [HVCNTTPoly; HVC_WIDTH << 1] =
            std::array::from_fn(|i| HVCNTTPoly::from(&inputs[i]));
        let res = pointwise_dot(&self.param_h, &inputs_ntt);

        // convert the polynomial from NTT domain back to integers
        (&res).into()
    }

    pub fn decom_then_hash(&self, left: &HVCPoly, right: &HVCPoly) -> HVCPoly {
        self.hash_separate_inputs(&left.decompose_r(), &right.decompose_r())
    }

    pub fn hash_separate_inputs(&self, left: &[HVCPoly], right: &[HVCPoly]) -> HVCPoly {
        assert_eq!(left.len(), HVC_WIDTH);
        assert_eq!(right.len(), HVC_WIDTH);

        let inputs_ntt: [HVCNTTPoly; HVC_WIDTH << 1] = std::array::from_fn(|i| {
            if i < HVC_WIDTH {
                HVCNTTPoly::from(&left[i])
            } else {
                HVCNTTPoly::from(&right[i - HVC_WIDTH])
            }
        });
        HVCPoly::from(&pointwise_dot(&self.param_h, &inputs_ntt))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn test_hash() {
        let mut rng = ChaCha20Rng::from_seed([0u8; 32]);

        let hasher = HVCHash::init(&mut rng);

        let inputs: Vec<HVCPoly> = (0..HVC_WIDTH << 1)
            .map(|_| HVCPoly::rand_poly(&mut rng))
            .collect();
        let output = hasher.hash(&inputs);
        let (left, right) = inputs.split_at(HVC_WIDTH);
        assert_eq!(output, hasher.hash_separate_inputs(left, right));
    }

    #[test]
    fn test_homomorphism() {
        let mut rng = ChaCha20Rng::from_seed([0u8; 32]);
        let hasher = HVCHash::init(&mut rng);

        for _ in 0..10 {
            // additive homomorphic
            {
                let poly1 = HVCPoly::rand_poly(&mut rng);
                let decomposed_poly1 = poly1.decompose_r();
                let poly2 = HVCPoly::rand_poly(&mut rng);
                let decomposed_poly2 = poly2.decompose_r();
                let r1 = HVCPoly::rand_ternary(&mut rng, 10);
                let r2 = HVCPoly::rand_ternary(&mut rng, 10);

                let decomposed_poly1: Vec<HVCPoly> =
                    decomposed_poly1.iter().map(|&x| r1 * x).collect();
                let decomposed_poly2: Vec<HVCPoly> =
                    decomposed_poly2.iter().map(|&x| r2 * x).collect();
                let decomposed: Vec<HVCPoly> = decomposed_poly1
                    .iter()
                    .zip(decomposed_poly2.iter())
                    .map(|(&x, &y)| x + y)
                    .collect();
                let poly_rec = HVCPoly::projection_r(&decomposed);
                let poly = poly1 * r1 + poly2 * r2;
                assert_eq!(poly, poly_rec);
            }
            // hash is homomorphic
            {
                let r1 = HVCPoly::rand_ternary(&mut rng, 10);
                let r2 = HVCPoly::rand_ternary(&mut rng, 10);

                let poly11 = HVCPoly::rand_poly(&mut rng);
                let poly12 = HVCPoly::rand_poly(&mut rng);
                let poly11_randomized: Vec<HVCPoly> =
                    poly11.decompose_r().iter().map(|&x| x * r1).collect();
                let poly12_randomized: Vec<HVCPoly> =
                    poly12.decompose_r().iter().map(|&x| x * r1).collect();

                let poly21 = HVCPoly::rand_poly(&mut rng);
                let poly22 = HVCPoly::rand_poly(&mut rng);
                let poly21_randomized: Vec<HVCPoly> =
                    poly21.decompose_r().iter().map(|&x| r2 * x).collect();
                let poly22_randomized: Vec<HVCPoly> =
                    poly22.decompose_r().iter().map(|&x| r2 * x).collect();

                let poly1 = hasher.decom_then_hash(&poly11, &poly12);
                let poly2 = hasher.decom_then_hash(&poly21, &poly22);
                let poly = poly1 * r1 + poly2 * r2;

                let polyx1_randomized: Vec<HVCPoly> = poly11_randomized
                    .iter()
                    .zip(poly21_randomized.iter())
                    .map(|(&x, &y)| x + y)
                    .collect();
                let polyx2_randomized: Vec<HVCPoly> = poly12_randomized
                    .iter()
                    .zip(poly22_randomized.iter())
                    .map(|(&x, &y)| x + y)
                    .collect();
                let poly_rec = hasher.hash_separate_inputs(&polyx1_randomized, &polyx2_randomized);
                assert_eq!(poly, poly_rec);
            }
        }
    }
}

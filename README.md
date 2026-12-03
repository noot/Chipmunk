Chipmunk: Better Synchronized Multi-Signatures from Lattices
------

This is an implementation of lattice-based multisignatures, originally for the paper [Chipmunk: Better Synchronized Multi-Signatures from Lattices](https://eprint.iacr.org/2023/1820). This fork is reparametrized for [Panetiere](https://github.com/flashbots/panetiere), and keeps only what Panetiere uses: the homomorphic vector commitment's hash tree and the polynomial ring math. The signature scheme (the one-time signatures, their aggregation and the aggregated paths) is removed.

# Citation

```bibtex
@misc{cryptoeprint:2023/1820,
      author = {Nils Fleischhacker and Gottfried Herold and Mark Simkin and Zhenfei Zhang},
      title = {Chipmunk: Better Synchronized Multi-Signatures from Lattices},
      howpublished = {ACM CCS 2923},
      year = {2023},
      doi = {3576915.3623219},
      note = {\url{https://eprint.iacr.org/2023/1820}},
      url = {https://eprint.iacr.org/2023/1820}
}
```

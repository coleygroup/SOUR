# Attribution

`src/mist/` is the MIST implementation of [coleygroup/MIST](https://github.com/coleygroup/MIST), which builds on
the MIT-licensed [samgoldman97/mist](https://github.com/samgoldman97/mist) by Samuel Goldman and colleagues
(*Annotating metabolite mass spectra with domain-inspired chemical formula transformers*, Nature Machine
Intelligence 5, 965–979 (2023), <https://doi.org/10.1038/s42256-023-00708-3>). Its copyright notice is preserved
in [LICENSE.md](LICENSE.md).

The GLACIER inference code in `src/mist/glacier/` derives from [ms-pred](https://github.com/coleygroup/ms-pred);
its copyright and MIT license are reproduced in [LICENSES/ms-pred.txt](LICENSES/ms-pred.txt). GLACIER is
described in [GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem](https://arxiv.org/abs/2606.29161).

The SOUR decoder uses the SAFE representation and the SAFE-GPT tokenizer and corpus from
[datamol-io/safe](https://github.com/datamol-io/safe).

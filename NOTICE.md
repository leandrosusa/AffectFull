# Attribution and reuse

Leandros Stefanopoulos and Aggelos K. Katsaggelos, Northwestern University, developed the AffectFull study. See [CITATION.cff](CITATION.cff) for citation metadata.

The original control and generation package under [pipeline/affect_corpus](pipeline/affect_corpus) carries its [MIT license](pipeline/affect_corpus/LICENSE). The source has been formatted for this release. The portable runner and offline verification scripts accompany the study.

No additional license is granted here for the other code, data, fitted parameters or graphics. Contact the authors about uses requiring permission. The model names and version identifiers in the configuration files identify external dependencies. Their providers' terms apply separately.

The package excludes the OASIS photographs, foundation model weights and individual responses. The stored calibration coefficients and predictions support evaluation of the reported results. Researchers who wish to fit new models should obtain the source materials from their providers.

The study used Z-Image and SDXL Base 1.0, a GPT-5.4 nano vision judge, SigLIP2 semantic embeddings and DINOv2 features. See the [study configuration](pipeline/configs/study.yaml) and [comparison configuration](pipeline/configs/comparison.json) for the model revisions. The primary judge's content checks are automated research measures. Additional human review is appropriate before presenting generated stimuli to participants.

# Observation Note — What Did I Learn?

## Fine-Tuning MusicGen for Indian Classical Music

Starting the experiment, the pre-trained MusicGen-small could produce audio that *sounded* vaguely Indian when prompted — the timbre was roughly right — but pitch analysis revealed it was ignoring the specific svara (note) set of the requested raga. The model defaulted to roughly equal energy across all 12 chromatic pitches, earning a Svara Purity Score of just 0.39. After adapter fine-tuning on Saraga, this rose to 0.58, a 49% improvement.

The most surprising finding was how **much the raga name token matters in isolation**. Ablating just the phrase "Raga Yaman" from the prompt dropped purity by 0.14 — far more than removing tempo, tradition, or mood descriptors. The T5 encoder clearly encodes raga names with unique embeddings that guide the transformer's pitch priors far more powerfully than prose descriptions.

A second surprise was the **CFG sweet spot at γ = 3.5**. Above γ = 6, the model began looping a short motif obsessively — technically "on-scale" but musically incoherent. High guidance collapsed diversity without improving raga authenticity.

Finally, adapter fine-tuning's tiny footprint (~1.2M trainable parameters) prevented overfitting even with only ~5 hours of training audio — the frozen base model acted as an effective regulariser.

**Word count: 196**

# Pretraining and distillation

Labels are often scarce, while data without labels is not. This example trains an encoder without labels, adds a classifier with only 8 labels, and passes the result to a smaller model. All steps use a normal [CNNBase](../api/models/CNNBase) and Trainer. Only the loss and the batches change.

| Step | Loss | Labels |
| --- | --- | --- |
| Contrastive pretraining (SimCLR) | [nt_xent](../api/objectives/nt_xent) of two changed versions of each signal | None |
| Classifier on the frozen encoder | Cross entropy | 8 |
| Distillation into a smaller model | [distillation](../api/objectives/distillation) of the outputs of both models | None |

```{literalinclude} /examples/representation.py
:language: python
```

Run `python representation.py`. With the same 8 labels, a random encoder reaches an accuracy of about 0.6, and the pretrained one 1.0. The student has a quarter of the parameters. These numbers belong to this simple data. Compare with a random encoder on your own data as well.

- `augment` decides what the encoder learns to ignore. Here it changes the start, the volume and the noise. Never change what separates your classes, such as the frequency here.
- `nt_xent` compares each sample with all others in the batch, so larger batches help. With several GPUs, each process only compares its own samples.
- If you have labels for the student as well, add their loss to the distillation loss.
- Other methods, such as hiding a part of the input and reconstructing it, need only a function for the collator and a loss. The package has no special parts for them.

# Add-ons

A task subclass should not have to implement checkpoint writing, precision handling, distributed processes or metrics delivery from scratch. Add-ons extend the training class while task-specific methods remain in the subclass.

`Trainer.add_on(*classes)` returns a new class, not a Trainer instance. A concrete task subclass can be extended before instantiation. The legacy [AddOnBase](../api/trainer/AddOnBase) contract uses apply to return a wrapped subclass.

| Component | Role | Current limitation |
| --- | --- | --- |
| [StateManagerAddon](../api/trainer/StateManagerAddon) | Checkpoint I/O | Versioned resume and scheduler state are pending |
| [PrecisionMixerAddon](../api/trainer/PrecisionMixerAddon) | Precision execution | Actual AMP overflow and mixed-precision verification pending |
| [MultiGPUAddon](../api/trainer/MultiGPUAddon) | Distributed execution | Real multi-GPU evidence pending |
| Web loggers | Optional W&B / Neptune integrations | Credential-dependent integration is not validated by CPU tests |

Do not assume every ordering or combination of legacy add-ons is safe. Deterministic conflict validation and the typed lifecycle are planned work, not claims about the current release.

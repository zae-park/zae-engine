# Phase 0 audit · 2026-12-21

Baseline 69422c506bd58e7a9908affa9023bfa4f4858eb4 on both main and dev. See [CURRENT.md](CURRENT.md) for the installation recipe and final results.

## Branches and PRs

[168 PRs](pull-requests.md) were closed, including three without merge (#22, #119, #136). No open PRs. No remote branch changes.

Compared 69422c5...34becb622af65dc708d4908a5469dbf746bbf998 (feat/trainer), eight files, +325/-28.

- _trainer.py — recovered ProgressChecker.set_epoch with positive integer validation and state-preservation tests. Deferred unrestricted kwargs until consumers are specified.
- addons/core.py, mpu.py, state_manager.py, web_logger.py — addon_case and core(data) need explicit ordering, conflict and lifecycle rules under #181.
- addons/signal_handler.py, addons/__init__.py and test_signal_handler.py — direct I/O, save and sys.exit from the handler are unsafe for coordinated training. Rework in Phase 1 with deferred shutdown, restored handlers and rank-aware tests.

## Packaging

Version 0.7.6 had no tracked poetry.lock. Deep dependencies used CUDA 11.7 indexes on non-Darwin systems, while wheels omitted torch and other runtime requirements. CPU versions are pinned in the workflow and requirements-cpu-py311.txt. These pins do not lock optional development groups or CUDA. Use matching torch and torchvision builds from the intended device index. Gensim and torchvision remain in the deep group. BERT and web loggers use extras.

## Source review

The tracked baseline had eight explicit TODO markers and no FIXME markers in Python. Trainer steps and AddOnBase.apply are extension points. DDPM schedules, BERT mapping and residual dilation have unsupported branches. The ResNet fc pass preserves keys. The initializer skips LayerNorm intentionally, but its general fallback does not implement the documented Kaiming initialization. Check this before changing model defaults.

The five empty IoU and MSE tests below were replaced. Two example train_step methods are inference-only. StateManager.save_result remains a Phase 1 stub. Other empty bodies include test fixtures, a decorator dummy and a CLI group. Static markers cannot establish semantic completeness.
## Python marker inventory

```
zae_engine/examples/ddpm_mnist.py:139:            raise NotImplementedError(f"Schedule '{schedule}' is not implemented.")
zae_engine/metrics/iou.py:42:    # TODO: this function works for 1-dimensional arrays or tensors, 2 or greater dimensional mode will be update.
zae_engine/models/builds/autoencoder.py:91:                # TODO : check last layer in encoder using named_parameter or named_modules
zae_engine/models/builds/autoencoder.py:123:    # TODO: add HookManager
zae_engine/models/builds/cnn.py:33:        self.dilation = dilation  # TODO: apply atrous convolution
zae_engine/models/builds/transformer.py:7:# TODO: implement Scaled-Dot Product Attention (SDPA).
zae_engine/models/converter/dim_converter.py:134:                # TODO: add weight correction
zae_engine/models/converter/dim_converter.py:213:        # TODO 2. apply them to new model
zae_engine/models/foundations/bert.py:72:            raise NotImplementedError
zae_engine/nn_night/blocks/resblock.py:46:            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
zae_engine/trainer/_trainer.py:350:        raise NotImplementedError("train_step must be implemented by subclasses")
zae_engine/trainer/_trainer.py:382:        raise NotImplementedError("test_step must be implemented by subclasses")
zae_engine/trainer/addons/core.py:107:        raise NotImplementedError("Add-on must implement the apply method.")
zae_engine/trainer/addons/state_manager.py:96:                # TODO: Save result for validation set (or test)
```

## Empty bodies at initial inspection

- `tests/examples/test_classification1D.py:10` — `setUp`
- `tests/examples/test_segmentation1D.py:13` — `setUp`
- `tests/loss/test_iou.py:9` — `setUp`
- `tests/loss/test_iou.py:12` — `test_mIoU`
- `tests/loss/test_iou.py:15` — `test_gIoU`
- `tests/loss/test_loss.py:14` — `setUpClass`
- `tests/loss/test_loss.py:17` — `setUp`
- `tests/loss/test_loss.py:21` — `tearDown`
- `tests/loss/test_norm.py:11` — `setUpClass`
- `tests/loss/test_norm.py:14` — `setUp`
- `tests/loss/test_norm.py:17` — `tearDown`
- `tests/loss/test_norm.py:20` — `test_mse`
- `tests/metrics/test_iou.py:9` — `setUp`
- `tests/metrics/test_iou.py:12` — `test_mIoU`
- `tests/metrics/test_iou.py:15` — `test_gIoU`
- `tests/models/builds/test_cnn.py:14` — `setUpClass`
- `tests/models/builds/test_cnn.py:27` — `tearDown`
- `tests/models/foundations/test_resnet.py:12` — `setUpClass`
- `tests/models/foundations/test_resnet.py:20` — `tearDown`
- `tests/nn_night/blocks/test_spatial_attention.py:12` — `setUpClass`
- `tests/nn_night/blocks/test_spatial_attention.py:15` — `setUp`
- `tests/nn_night/blocks/test_spatial_attention.py:18` — `tearDown`
- `tests/nn_night/layers/test_involution.py:14` — `setUpClass`
- `tests/nn_night/layers/test_involution.py:22` — `tearDown`
- `tests/nn_night/test_activation.py:20` — `tearDown`
- `tests/schedulers/test_core.py:23` — `tearDownClass`
- `tests/schedulers/test_core.py:29` — `tearDown`
- `tests/schedulers/test_scheduler.py:21` — `tearDownClass`
- `tests/schedulers/test_scheduler.py:30` — `tearDown`
- `tests/utils/decorators/test_shape_check.py:177` — `dummy_function`
- `tests/utils/test_fileio.py:25` — `tearDown`
- `tests/utils/test_io.py:33` — `tearDown`
- `zae_cli/main.py:17` — `cli`
- `zae_engine/examples/classification1D.py:42` — `train_step`
- `zae_engine/examples/segmentation1D.py:41` — `train_step`
- `zae_engine/trainer/addons/state_manager.py:95` — `save_result`

The refreshed comparison against 69422c5 counts 33 commits unique to dev and 10 unique to feat/trainer. The previous 32-behind figure predates the roadmap commit. No merge was performed.

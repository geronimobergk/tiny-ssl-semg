# Protocol definitions

Protocols are executable task definitions. Each protocol emits a `SplitBundle` with:

- split IDs (train/val/test, calibration/eval)
- block metadata (start/end indices)
- normalization policy
- SSL pretrain scope

## loso_cross_subject

- Hold out one subject for testing.
- Normalization policy: `fit_on_train`.
- SSL scope is controlled by `ssl_pretrain_scope`.

## subject_adaptation

- Single subject split into contiguous calibration/eval blocks.
- Normalization policy: `fit_on_calibration`.
- Boundary windows are discarded.

# Spec Delta

## Purpose

Lets callers choose model and context parameters from the free device memory, the available RAM and the CPUs of the machine before a model is loaded, using the heuristics of the vendored llama.cpp release.

## ADDED Requirements

### Requirement: MoE cache argument fit
With the `common` feature, `LlamaModelParams::fit_moe_cache` SHALL apply the vendored release's MoE cache argument selection to a model's parameters and its context parameters, in place, before the model is loaded. It SHALL be able to choose the expert placement, the MoE cache size, the batch and ubatch sizes, the load mode and the thread counts. It SHALL NOT allocate the model's weights.

#### Scenario: Model larger than device memory
- **WHEN** a caller with default parameters fits a mixture-of-experts model that does not fit in the free device memory
- **THEN** the model parameters hold an override that keeps the experts in host memory, the context parameters hold a MoE cache size above 0, and loading the model and creating a context with the fitted parameters succeeds

#### Scenario: Model fits in device memory
- **WHEN** a caller fits a model that fits in the free device memory with the margin
- **THEN** no parameter changes, and the report says that nothing changed

#### Scenario: Model without experts
- **WHEN** a caller fits a model that has no expert tensors
- **THEN** no parameter changes, and the report says that nothing changed

#### Scenario: CPU share is never chosen
- **WHEN** a fit changes parameters and the caller did not set a MoE cache CPU share
- **THEN** the CPU share is still 0

### Requirement: Caller-set parameters are kept
The MoE cache fit SHALL change only parameters the caller did not set. A parameter counts as set when its value differs from the vendored release's default. The caller SHALL also be able to mark the load mode, the thread counts, the batch size and the ubatch size as kept while they hold their default value. Tensor overrides and a non-zero cache size set before the call SHALL be kept as they are.

#### Scenario: Non-default ubatch kept
- **WHEN** a caller sets an ubatch size other than the default and runs the fit
- **THEN** the ubatch size after the fit equals the value the caller set

#### Scenario: Default value marked as kept
- **WHEN** a caller leaves the load mode at its default, marks the load mode as kept, and runs the fit
- **THEN** the load mode after the fit is still the default

#### Scenario: Caller placed the tensors
- **WHEN** a caller adds a tensor override before the fit
- **THEN** the fit adds no expert override, and the caller's overrides are unchanged and in the same order

### Requirement: MoE cache fit report
The MoE cache fit SHALL return a report that states whether any parameter changed, whether the call moved the experts to host memory, and the resulting cache size, batch size, ubatch size, load mode and thread counts. The report SHALL agree with the parameters after the call.

#### Scenario: Report matches the parameters
- **WHEN** a fit returns a report
- **THEN** each value in the report equals the value read from the model or context parameters after the call

#### Scenario: Nothing changed
- **WHEN** a fit changes no parameter
- **THEN** the report's changed flag is false, and its values equal the parameters from before the call

### Requirement: MoE cache fit leaves parameters consistent
The MoE cache fit SHALL either apply a complete set of choices or leave every parameter as it was. It SHALL return an error, with every parameter unchanged, when the list of model files is empty. When the vendored release cannot measure the model or finds no room for a cache, the fit SHALL succeed with nothing changed.

#### Scenario: Empty path list
- **WHEN** a caller runs the fit with no model file
- **THEN** it returns an error and no parameter changes

#### Scenario: Unreadable model file
- **WHEN** a caller runs the fit with a path that does not exist
- **THEN** no parameter changes, and the report says that nothing changed

#### Scenario: Tensor split mode
- **WHEN** a caller sets the split mode to tensor parallelism and runs the fit
- **THEN** no parameter changes, and the report says that nothing changed

### Requirement: MoE cache fit accounts for a draft
The MoE cache fit SHALL be able to measure a draft together with the target: either an MTP context on the target's weights or a separate draft model. The caller SHALL be able to state that the draft context is created linked to the target context, so that compute buffers the two contexts share are counted once.

#### Scenario: MTP context measured
- **WHEN** a caller fits a model that has an MTP head and names an MTP draft
- **THEN** the fit completes, and the chosen cache size is not larger than the one chosen for the same model without a draft

#### Scenario: Separate draft model measured
- **WHEN** a caller fits a target model and names the files of a separate draft model
- **THEN** the fit completes and returns a report

### Requirement: MoE cache fit composes with the layer fit
A caller SHALL be able to run the MoE cache fit and then `fit_params` on the same parameters. The overrides and cache size chosen by the MoE cache fit SHALL count as set by the caller in the layer fit.

#### Scenario: Both fits in order
- **WHEN** a caller runs `fit_moe_cache`, then `fit_params`, then loads the model and creates a context
- **THEN** the overrides and cache size from the MoE cache fit are still in the parameters, and the load and the context creation succeed

### Requirement: Layer fit counts shared compute buffers once
`FitExtraModel` SHALL carry a flag that states that the extra context is created linked to the main context. When it is set and both contexts can share their compute buffers on the same devices, `fit_params` SHALL count the larger compute buffer once. Otherwise it SHALL count both. **BREAKING**: `FitExtraModel` is built with a constructor; struct literals no longer compile.

#### Scenario: Flag defaults to not shared
- **WHEN** a caller builds a `FitExtraModel` with the constructor and does not set the flag
- **THEN** the fit counts the compute buffers of both contexts, as before this change

#### Scenario: Shared compute buffers
- **WHEN** a caller sets the flag for an MTP context and runs `fit_params` on a model that needs a reduced context to fit
- **THEN** the fitted context size is greater than or equal to the one fitted without the flag

#### Scenario: Struct literal fails to compile
- **WHEN** downstream code builds `FitExtraModel { .. }` with a struct literal
- **THEN** compilation fails

### Requirement: Available system memory query
With the `common` feature, the crate SHALL report the RAM that the system can give without swapping, as the vendored release computes it, with a cgroup memory limit applied when one is set. It SHALL report that the value is unknown instead of returning 0.

#### Scenario: Value known
- **WHEN** a caller calls `memory_available()` on a platform where the vendored release can read the available memory
- **THEN** it returns `Some(bytes)` with `bytes` greater than 0

#### Scenario: Value unknown
- **WHEN** the vendored release reports 0
- **THEN** `memory_available()` returns `None`

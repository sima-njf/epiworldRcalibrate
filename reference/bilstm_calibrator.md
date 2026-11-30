# Create a BiLSTM calibrator from a saved model directory

The saved model determines the number of inputs and outputs.
`known_names` tells the R wrapper which named values from `...` should
be sent to Python. Nothing here assumes SIR or SEIR. Targets trained on
the log scale, named `log_<name>` (for example `log_preval`), are
returned as `<name>` on the original scale.

## Usage

``` r
bilstm_calibrator(
  model_dir,
  known_names,
  type = "generic",
  name = "BiLSTM",
  post_process = derive_crate,
  device = "auto"
)
```

## Arguments

- model_dir:

  Directory containing model.pt and the saved scalers.

- known_names:

  Names of known parameters expected by the model.

- type:

  Epidemiological model label.

- name:

  Calibrator label.

- post_process:

  Result transformation. By default, the same as the pretrained SIR
  model: when the model predicts `ptran` and `R0` and `recov` is known,
  `crate` is set to `R0 * recov / ptran` (replacing the network's own
  `crate`, or added when the model has no `crate` target). Use
  `function(x, ...) x` to keep the raw network output.

- device:

  Where to run the model: `"auto"` (a GPU when PyTorch can use one,
  otherwise the CPU), `"cuda"` or `"cpu"`.

## Value

A `calibrator` object.

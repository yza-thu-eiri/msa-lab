# Pytest and Debugger Workflow

## Purpose

Use deterministic pytest drivers to enter the real learner-owned function and inspect the first incorrect semantic transition. Do not maintain a second copied implementation in a notebook or scratch file.

## Test lanes

| Lane | Purpose | Expected status during work |
|---|---|---|
| `tests/` | stable dense-seed baseline | should stay green |
| `learning_tasks/` | read-only chapter contract | fails until the chapter is complete |
| `learning_debug/` | focused breakpoint drivers | may fail during work |
| `learning_transfer/` | optional robustness checks | optional; may fail |

The default pytest configuration discovers only `tests/`. Run chapter and debugger files explicitly.

## Basic debugger loop

1. Read the active Task Card and identify the function the learner owns.
2. Open the corresponding file under `src/msa_lab/`.
3. Run the matching debugger driver with output enabled:

   ```bash
   python -m pytest -q -s learning_debug/phase1/<matching_driver>.py
   ```

4. Set breakpoints inside the learner-owned function.
5. Inspect the actual inputs and intermediate values: shape, axis meaning, dtype, device, contiguity when relevant, and representative values.
6. Identify the first semantic transition that is incorrect. Do not patch several downstream symptoms at once.
7. Change only the current checkpoint's implementation, then rerun the narrowest diagnostic.
8. Once the checkpoint is sound, run the chapter acceptance suite and then the stable baseline.

## Test visibility

Acceptance tests are contracts and evidence, not default answer sheets. Start from the Task Card and learner implementation. Inspect only the assertion relevant to an observed failure unless the learner explicitly requests a full test review.

Debugger drivers are diagnostic tools. They do not replace the acceptance suite and do not prove a chapter Gate by themselves.

## Platform notes

Use `python -m pytest` after activating the virtual environment. On Windows, the equivalent is to invoke `.venv\Scripts\python.exe -m pytest` from PowerShell.

Never claim a test passed without observing the command output and exit status.

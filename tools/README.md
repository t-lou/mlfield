# tools

Standalone helpers; none of them is imported by the experiments. Run from the repository root.

| Script | Purpose |
| --- | --- |
| `gpu_monitor.py` | print GPU utilization and memory from `nvidia-smi` every 2 s |
| `run_smoke_tests.py` | run the `_smoke_test()` function of the given files or folders (default: `components`) |
| `download_kaggle_dataset.py` | download and extract a Kaggle dataset (needs `~/.kaggle/kaggle.json`) |
| `gen_data.py` | generate random test images or 3D data |
| `vis_pcd.py` | minimal PCD viewer (pypcd4 + pyvista) |
| `ckpt_cuda2cpu.py` | convert a GPU checkpoint to CPU tensors |
| `update_ckpt_with_model.py` | carry a checkpoint over to a changed architecture by interpolating tensors |
| `clean_every_n.py` | thin out `name_<index>` checkpoint files: keeps index 0, the last and every n-th, dry run unless confirmed |
| `pyextract.py` | bundle an entry script plus the local code it needs into one minimal script |
| `trimm_code_for_ai.py` | strip docstrings and blank lines from code before pasting it into a chat (GTK) |
| `render_equation.py` | render an equation with matplotlib |
| `memory_estimation.py` | memory estimation draft; it still imports `common.params`, which no longer exists, so it does not run as is |

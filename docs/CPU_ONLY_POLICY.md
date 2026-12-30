# CPU-only policy

1. Every training, feature, inference and timing run of this project uses a CPU.
2. The two pretrained networks were trained by others. We do not know or claim that their training ran on CPUs.
3. ONNX Runtime sessions are opened with `CPUExecutionProvider` only. MediaPipe is opened with the CPU delegate.
4. MediaPipe loads libEGL and libGLESv2 when it starts. They have to be installed even though the CPU delegate does the work.
5. Thread counts can be set. Numeric libraries read them from `configs/cpu/default.json` or `--threads`, ONNX Runtime from the program, and the timing programs bind each process to one or four cores.
6. Notebooks and the continuous integration workflow use CPU machines and install no GPU package.
7. Timings name the processor, the number of cores and the frames used. They hold for that machine.

`presenq doctor` checks the environment and searches the source for GPU calls. `tests/unit/test_library.py` checks the provider and the thread count.

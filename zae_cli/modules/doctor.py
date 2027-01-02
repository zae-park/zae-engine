import locale
import os
from importlib.metadata import PackageNotFoundError, version
import platform
import subprocess
import sys
import threading

import click
import psutil

EXTRAS = {"bert": "transformers", "mlflow": "mlflow", "web_log": "wandb", "onnx": "onnxruntime"}


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def check_versions():
    extras = [f"  - {name}: {package} {_version(package) or 'not installed'}" for name, package in EXTRAS.items()]
    return (
        f"zae-engine {_version('zae-engine') or '(source)'}, Python {platform.python_version()}\n"
        "Extras:\n" + "\n".join(extras)
    )


def check_os_info():
    os_info = platform.uname()
    return f"Operating System: {os_info.system} {os_info.release} {os_info.version} {os_info.machine}\nLocale: {locale.getlocale()}"


def _cpu_name():
    """The model on Linux, where platform.processor() only knows the architecture."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as file:
            return next((line.partition(":")[2].strip() for line in file if line.startswith("model name")), None)
    except OSError:
        return None


def check_cpu_info():
    cpu_count = psutil.cpu_count(logical=False)
    logical_cpu_count = psutil.cpu_count(logical=True)
    cpu_info = _cpu_name() or platform.processor() or platform.machine()
    cpu_details = f"CPU: {cpu_info} ({cpu_count} physical cores, {logical_cpu_count} logical cores)"
    if platform.system() == "Darwin" and "arm" in platform.machine().lower():
        cpu_details += "\nDetected Apple Silicon (M1, M2 series)"
    return cpu_details


def check_torch_info():
    try:
        import torch

        torch_version = torch.__version__
        details = [f"[✓] PyTorch is installed. Version: {torch_version}"]

        # GPU information
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            details.append(f"GPUs: {gpu_count} available")
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                details.append(f"  - GPU {i}: {gpu_name}")

            # CUDA and cuDNN information
            cuda_version = torch.version.cuda
            cudnn_version = torch.backends.cudnn.version()
            details.append(f"CUDA Version: {cuda_version}")
            details.append(f"cuDNN Version: {cudnn_version}")
        else:
            details.append("GPUs: No GPU available")

        # Additional check for CUDA_HOME
        try:
            from torch.utils.cpp_extension import CUDA_HOME
        except ImportError:  # needs setuptools, which PyTorch itself does not
            CUDA_HOME = os.environ.get("CUDA_HOME")
        if CUDA_HOME:
            details.append(f"CUDA_HOME: {CUDA_HOME}")
        else:
            details.append("CUDA_HOME: Not found")

        return "\n".join(details)

    except ImportError:
        return "[✗] PyTorch is not installed."


def check_nvidia_smi(verbose=False):
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if result.returncode != 0:
            message = (result.stdout + result.stderr).strip()
            return f"[✗] NVIDIA SMI: The driver does not answer.\n{message}".strip()
        output = f"NVIDIA SMI:\n{result.stdout}"
        if verbose:
            # Fetch additional details if verbose flag is set
            detailed_result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv"],
                capture_output=True,
                text=True,
            )
            output += f"\nDetailed GPU Info:\n{detailed_result.stdout}"
        return output
    except FileNotFoundError:
        return "[✗] NVIDIA SMI: Not found. Please ensure NVIDIA drivers are installed."


def check_gpu_use(smi):
    """Return why PyTorch does not use the GPU that the driver reports, or None."""
    if not smi.startswith("NVIDIA SMI:\n"):
        return None
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return None
    if torch.version.cuda is None:
        return (
            "[✗] There is an NVIDIA GPU, but this PyTorch only supports the CPU.\n"
            "Install a build with CUDA: https://pytorch.org/get-started/locally/"
        )
    return (
        f"[✗] There is an NVIDIA GPU, but PyTorch cannot use it. This build needs CUDA {torch.version.cuda}.\n"
        "Check CUDA_VISIBLE_DEVICES, update the driver or install another build of PyTorch."
    )


def spinner_function(stop_event):
    while True:
        for symbol in "-/|\\":
            click.echo(f"\r{symbol}", nl=False)
            if stop_event.wait(0.1):
                click.echo("\r", nl=False)
                return


def _with_spinner(check, **kwargs):
    """Return the result of a check. Show that it is running, unless the output goes to a file."""
    if not sys.stdout.isatty():
        return check(**kwargs)
    stop_event = threading.Event()
    spinner_thread = threading.Thread(target=spinner_function, args=(stop_event,), daemon=True)
    spinner_thread.start()
    try:
        return check(**kwargs)
    finally:
        stop_event.set()
        spinner_thread.join()


def _mark(line):
    """Color the mark in terminals. Use words where the encoding has no such symbols, such as pipes on Windows."""
    try:
        "✓✗".encode(sys.stdout.encoding or "utf-8")
        words = {}
    except (UnicodeEncodeError, LookupError):
        words = {"[✓]": "[OK]", "[✗]": "[FAILED]"}
    for mark, color in (("[✓]", "green"), ("[✗]", "red")):
        if line.startswith(mark):
            return click.style(words.get(mark, mark), fg=color) + line[len(mark) :]
    return line


def _print_check(title, result):
    first, *others = result.splitlines()
    click.echo(_mark(f"{title}{first}"))
    for line in others:
        click.echo(f"    {line}")


def run_doctor(verbose=None):
    click.echo("Running zae doctor...\n")
    _print_check("[✓] ", _with_spinner(check_versions))
    _print_check("[✓] ", _with_spinner(check_os_info))
    _print_check("[✓] ", _with_spinner(check_cpu_info))
    # These results contain their own mark.
    _print_check("", _with_spinner(check_torch_info))
    smi = _with_spinner(check_nvidia_smi, verbose=verbose)
    click.echo(_mark(smi))
    problem = check_gpu_use(smi)
    if problem:
        _print_check("", problem)
    click.echo("\nzae doctor check complete.")

"""Check the selected Python environment and CUDA without starting training."""
import argparse
import importlib.util
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('environment', 'probe', 'verify'), default='verify')
    args = parser.parse_args()
    print('Python:', sys.executable)
    print('Python version:', sys.version.split()[0])
    if args.mode == 'environment':
        if not (3, 11) <= sys.version_info[:2] <= (3, 13):
            print('Use Python 3.11-3.13.', file=sys.stderr)
            return 1
        if sys.platform != 'win32' or platform.machine().upper() != 'AMD64':
            print('The PowerShell installer selects Windows x64 CUDA wheels.', file=sys.stderr)
            return 1
        return 0
    if importlib.util.find_spec('torch') is None:
        print('PyTorch: not installed')
        return 1
    try:
        import torch
        print('PyTorch:', torch.__version__)
        print('PyTorch CUDA runtime:', torch.version.cuda)
        available = torch.cuda.is_available()
        print('CUDA available:', available)
        version = tuple(int(x) for x in torch.__version__.split('+', 1)[0].split('.')[:2])
        if not (2, 6) <= version < (3, 0) or torch.version.cuda is None or not available:
            print('A CUDA-enabled PyTorch >= 2.6, < 3 with working GPU access is required.', file=sys.stderr)
            return 1
        if args.mode == 'probe':
            return 0
        import transformers
        print('Transformers:', transformers.__version__)
        x = torch.ones((2, 2), device='cuda')
        torch.cuda.synchronize()
        if x.sum().item() != 4:
            raise RuntimeError('CUDA tensor check produced an unexpected result.')
        free, total = torch.cuda.mem_get_info()
        print('GPU:', torch.cuda.get_device_name(0))
        print(f'Available VRAM: {free / 1024**3:.2f} / {total / 1024**3:.2f} GiB')
        print('CUDA CHECK PASS')
        return 0
    except Exception as error:
        print(f'CUDA/dependency check failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

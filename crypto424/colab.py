"""Small environment helpers; no Drive mount, install or remote reads on import."""
from pathlib import Path
import importlib.util
import os
import subprocess
import sys


def find_project(preferred):
    """Resolve a Drive project or an already-unpacked local /content copy."""
    roots = [Path(preferred), Path('/content'), Path.cwd(), *Path.cwd().parents]
    for root in roots:
        if (root/'crypto424/__init__.py').is_file():
            return root.resolve()
    raise FileNotFoundError('Place main.ipynb beside crypto424/ in '+str(preferred)+
                            ', or unpack both together in /content and set PROJECT accordingly.')


def install_group_dependencies(include_prices=False):
    """Install only missing optional modules using the current notebook interpreter."""
    modules = {'duckdb':'duckdb', 'huggingface_hub':'huggingface_hub',
               'statsmodels':'statsmodels', 'patsy':'patsy', 'yaml':'pyyaml', 'pyarrow':'pyarrow'}
    if include_prices:
        modules['yfinance']='yfinance'
    missing = [dist for module,dist in modules.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])


def get_hf_token():
    """Prefer HF_TOKEN environment variable; then optional Colab Secrets access."""
    token=os.environ.get('HF_TOKEN')
    try:
        in_colab=importlib.util.find_spec('google.colab') is not None
    except ModuleNotFoundError:
        in_colab=False
    if not token and in_colab:
        from google.colab import userdata
        try:
            token=userdata.get('HF_TOKEN')
        except Exception:
            token=None
    return token


def ensure_social_dataset(data_path, allow_downloads=False):
    """Initialize the reference before its first use, without changing working directory."""
    data_path=Path(data_path)
    if (data_path/'scores.csv').is_file():
        return data_path
    if not allow_downloads:
        raise FileNotFoundError('Missing social-dimensions reference: '+str(data_path)+
                                '. Restore it or enable RUN_GROUP_DOWNLOADS and rerun setup.')
    repository=data_path.parent
    if repository.exists():
        raise FileNotFoundError('Reference directory exists but scores.csv is missing: '+str(repository))
    repository.parent.mkdir(parents=True,exist_ok=True)
    subprocess.check_call(['git','clone','--depth','1',
                           'https://github.com/CSSLab/social-dimensions.git',str(repository)])
    if not (data_path/'scores.csv').is_file():
        raise FileNotFoundError('Clone completed but expected scores.csv was not found: '+str(data_path))
    return data_path

"""Local LLM (Ollama / LM Studio): its server and models, Ollama on the CPU, and the backend's settings."""

import glob
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlsplit

from app.core.processing_mode import job_translators

LLM_TRANSLATOR = 'custom_openai'
SERVERS = {'Ollama': 'http://localhost:11434/v1', 'LM Studio': 'http://localhost:1234/v1', 'Custom': ''}
CPU_HOST = '127.0.0.1:11435'
CPU_URL = f'http://{CPU_HOST}/v1'
# What hides every GPU from Ollama: CUDA, and Vulkan, which Ollama uses as well
CPU_ONLY_ENV = {'CUDA_VISIBLE_DEVICES': '-1', 'HIP_VISIBLE_DEVICES': '-1',
                'GGML_VK_VISIBLE_DEVICES': '-1', 'OLLAMA_VULKAN': '0'}
KV_CACHE_GB = 1.0  # rough room a model needs on top of its file: context cache and buffers
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)  # no console window on Windows; the flag exists only there
DEFAULTS = {
    'llm_server': 'Ollama', 'llm_url': SERVERS['Ollama'], 'llm_model': '', 'llm_device': 'GPU',
    'llm_free_vram': True, 'llm_context_pages': 1, 'llm_timeout': 300, 'llm_max_lines': 20, 'llm_temperature': '',
}
Log = Callable[[str, str], None]


@dataclass(frozen=True)
class Model:
    name: str
    size: Optional[int] = None  # bytes, when the server says

    @property
    def label(self) -> str:
        return f'{self.name} · {self.size / 1e9:.1f} GB' if self.size else self.name


def llm_settings(settings: dict) -> dict:
    """A job's LLM settings, with the defaults for what an older job does not have."""
    return {key: default if settings.get(key) is None else settings[key] for key, default in DEFAULTS.items()}


def uses_llm(settings: dict) -> bool:
    return LLM_TRANSLATOR in job_translators(settings)


def ollama_root(url: str) -> str:
    """http://host:11434/v1/ -> http://host:11434, where Ollama's own API lives."""
    root = str(url).rstrip('/')
    return root[:-3] if root.endswith('/v1') else root


def check_url(url: str) -> str:
    """The URL if it is http(s) with a host; ValueError otherwise (a typo, an empty Custom box, file://...)."""
    parts = urlsplit(str(url).strip())
    try:
        parts.port  # raises for a port that is not a number
    except ValueError as error:
        raise ValueError(f'bad port in {url!r}') from error
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        raise ValueError(f'not an http address: {url!r}')
    return str(url).strip()


def server_url(settings: dict) -> str:
    """Where requests go: the app's CPU server when Ollama runs on the CPU, else the URL box."""
    s = llm_settings(settings)
    if s['llm_server'] == 'Ollama' and s['llm_device'] == 'CPU':
        return CPU_URL
    return str(s['llm_url'] or SERVERS.get(s['llm_server'], '')).strip()


def _get_json(url: str, timeout: float):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def list_models(base_url: str, timeout: float = 3.0) -> list:
    """The server's models (GET /v1/models), with sizes from Ollama's /api/tags when it is Ollama.

    Raises OSError or ValueError when the server cannot be reached or does not answer like one.
    """
    listing = _get_json(check_url(base_url).rstrip('/') + '/models', timeout)
    if not isinstance(listing, dict) or not isinstance(listing.get('data'), list):
        raise ValueError('the server did not answer like an OpenAI API (/v1/models)')
    names = [m['id'] for m in listing['data'] if isinstance(m, dict) and m.get('id')]
    try:
        tags = _get_json(ollama_root(base_url) + '/api/tags', timeout).get('models', [])
        sizes = {m.get('name'): m.get('size') for m in tags}
    except (OSError, ValueError):
        sizes = {}  # LM Studio and others have no /api/tags
    return [Model(name, sizes.get(name)) for name in names]


def fit_text(model: Optional[Model], vram_gb: float, device: str) -> str:
    """How the chosen model fits the machine, in a few words."""
    if model is None or not model.size:
        return ''
    need = model.size / 1e9 + KV_CACHE_GB
    if device == 'CPU':
        return f'ใช้แรมเครื่อง ~{need:.1f} GB · การ์ดจอว่างให้เกม'
    if vram_gb <= 0:
        return f'ต้องใช้ ~{need:.1f} GB'
    if need <= vram_gb:
        return f'ต้องใช้ ~{need:.1f} GB · การ์ดจอ {vram_gb:.0f} GB · ลงการ์ดจอได้ทั้งตัว'
    return f'ต้องใช้ ~{need:.1f} GB · การ์ดจอ {vram_gb:.0f} GB · ส่วนที่เกินจะรันบน CPU (ช้าลง)'


def context_pages(settings: dict) -> int:
    """--context-size for a job: how many earlier pages the LLM sees (0 when it does not use the LLM)."""
    if not uses_llm(settings):
        return 0
    try:
        return max(0, int(llm_settings(settings)['llm_context_pages']))
    except (TypeError, ValueError):
        return 0


def backend_env(settings: dict) -> dict:
    """The CUSTOM_OPENAI_* variables for a backend run, when the job translates with the local LLM."""
    if not uses_llm(settings):
        return {}
    s = llm_settings(settings)
    return {
        'CUSTOM_OPENAI_API_BASE': server_url(s),
        'CUSTOM_OPENAI_MODEL': str(s['llm_model']).strip(),
        'CUSTOM_OPENAI_TIMEOUT': str(s['llm_timeout']),
        'CUSTOM_OPENAI_MAX_LINES': str(s['llm_max_lines']),
        'CUSTOM_OPENAI_TEMPERATURE': str(s['llm_temperature']).strip(),
        'CUSTOM_OPENAI_UNLOAD': '1' if s['llm_free_vram'] else '',
    }


def prompt_presets(configs_dir: str) -> list:
    """The prompt files a user can pick, by file name."""
    files = glob.glob(os.path.join(configs_dir, '*.yaml')) + glob.glob(os.path.join(configs_dir, '*.yml'))
    return sorted(os.path.basename(f) for f in files)


def system_prompt(preset_path: str, to_lang: str) -> str:
    """The system prompt a preset gives custom_openai (its 'ollama' section first, as the backend reads it)."""
    import yaml

    with open(preset_path, encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    section = data.get('ollama') if isinstance(data.get('ollama'), dict) else {}
    template = section.get('chat_system_template') or data.get('chat_system_template') or ''
    return str(template).replace('{to_lang}', to_lang).strip()


def preset_temperature(preset_path: str, default: float = 0.5) -> float:
    """The temperature a preset sets (its 'ollama' section first), as the backend reads it."""
    import yaml

    try:
        with open(preset_path, encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        section = data.get('ollama') if isinstance(data.get('ollama'), dict) else {}
        return float(section.get('temperature', data.get('temperature', default)))
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return default


def api_key(project_dir: str) -> str:
    """CUSTOM_OPENAI_API_KEY as the backend sees it: the environment, else the project's .env file."""
    if os.environ.get('CUSTOM_OPENAI_API_KEY'):
        return os.environ['CUSTOM_OPENAI_API_KEY']
    try:
        from dotenv import dotenv_values

        return dotenv_values(os.path.join(project_dir, '.env')).get('CUSTOM_OPENAI_API_KEY') or 'ollama'
    except ImportError:
        return 'ollama'


def try_translation(base_url: str, model: str, prompt: str, text: str, timeout: float = 120.0,
                    temperature: float = 0.5, key: str = 'ollama') -> str:
    """Translate one line the way the backend asks, to check the server, model and prompt before a job."""
    body = {'model': model, 'temperature': temperature,
            'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': f'<|1|>{text}'}]}
    request = urllib.request.Request(
        check_url(base_url).rstrip('/') + '/chat/completions', data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)['choices'][0]['message']['content']
    return reply.replace('<|1|>', '').strip()


def find_ollama() -> Optional[str]:
    found = shutil.which('ollama')
    if found:
        return found
    path = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Ollama', 'ollama.exe')
    return path if os.path.isfile(path) else None


def _saved_user_variable(name: str) -> Optional[str]:
    """A user environment variable saved after this app started (Windows), e.g. OLLAMA_MODELS."""
    if os.name != 'nt':
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
            return str(winreg.QueryValueEx(key, name)[0])
    except OSError:
        return None


def is_up(root: str, timeout: float = 1.0) -> bool:
    try:
        _get_json(root.rstrip('/') + '/api/version', timeout)
        return True
    except (OSError, ValueError):
        return False


class OllamaServer:
    """An `ollama serve` the app starts when none is running: CPU-only on its own port, or a normal one."""

    def __init__(self, host: str, cpu_only: bool, exe: Optional[str] = None):
        self.host, self.cpu_only, self.exe = host, cpu_only, exe
        self.process = None
        self._lock = threading.Lock()  # the card and a job may both ask for the server at once

    @property
    def root(self) -> str:
        return f'http://{self.host}'

    def env(self, base: Optional[dict] = None) -> dict:
        env = dict(os.environ if base is None else base)
        env['OLLAMA_HOST'] = self.host
        if 'OLLAMA_MODELS' not in env:
            models = _saved_user_variable('OLLAMA_MODELS')
            if models:
                env['OLLAMA_MODELS'] = models
        if self.cpu_only:
            env.update(CPU_ONLY_ENV)
        return env

    def ensure_running(self, log: Log, wait_s: float = 30.0) -> bool:
        with self._lock:
            return self._ensure_running(log, wait_s)

    def _ensure_running(self, log: Log, wait_s: float) -> bool:
        if is_up(self.root):
            return True
        exe = self.exe or find_ollama()
        if not exe:
            log('ERROR', 'Ollama is not installed (ollama.com), or pick LM Studio / Custom in the LOCAL LLM card.')
            return False
        where = 'the CPU' if self.cpu_only else 'its default devices'
        log('PIPELINE', f'Starting Ollama on {where} at {self.host}...')
        try:
            self.process = subprocess.Popen(
                [exe, 'serve'], env=self.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=NO_WINDOW)
        except OSError as error:
            log('ERROR', f'Could not start Ollama ({exe}): {error}')
            return False
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and self.process.poll() is None:
            if is_up(self.root):
                return True
            time.sleep(0.5)
        log('ERROR', f'Ollama did not start at {self.host}.')
        self.stop()
        return False

    def stop(self) -> None:
        """Stop the server if this app started it, with the model runner it started; the user's own is left alone."""
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        if os.name == 'nt':  # terminate() would leave `ollama runner`, which holds the model in memory
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(process.pid)], capture_output=True,
                           creationflags=NO_WINDOW)
        else:
            process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()


class Servers:
    """The Ollama servers the app manages, one per host, so a job and the card share them."""

    def __init__(self, exe: Optional[str] = None):
        self.exe = exe
        self._servers = {}
        self._lock = threading.Lock()

    def for_settings(self, settings: dict) -> Optional[OllamaServer]:
        """The Ollama server a job needs the app to run, or None (LM Studio, Custom, or a remote Ollama)."""
        s = llm_settings(settings)
        if s['llm_server'] != 'Ollama':
            return None
        if s['llm_device'] == 'CPU':
            host, cpu_only = CPU_HOST, True
        else:
            parts = urlsplit(server_url(s))
            if parts.hostname not in ('localhost', '127.0.0.1'):
                return None
            host, cpu_only = f'{parts.hostname}:{parts.port or 11434}', False
        with self._lock:
            key = (host, cpu_only)
            if key not in self._servers:
                self._servers[key] = OllamaServer(host, cpu_only, self.exe)
            return self._servers[key]

    def prepare(self, settings: dict, log: Log) -> bool:
        """Make sure the job's LLM server answers; False when it cannot."""
        if not uses_llm(settings):
            return True
        if not str(llm_settings(settings)['llm_model']).strip():
            log('ERROR', 'Pick a model in the LOCAL LLM card (General & Translator) first.')
            return False
        try:
            check_url(server_url(settings))
        except ValueError as error:
            log('ERROR', f'Fix the Server URL in the LOCAL LLM card: {error}')
            return False
        server = self.for_settings(settings)
        return server.ensure_running(log) if server else True

    def stop_all(self) -> None:
        for server in self._servers.values():
            server.stop()

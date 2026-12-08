"""VRAM around a run: free what the app holds, read what other programs leave, and one model user at a time."""

import subprocess
from dataclasses import dataclass
from typing import Iterable, Optional

from app.core import local_llm

MIN_FREE_VRAM_GB = 4.0  # detection, OCR and inpainting at 1024 together, with some room to spare
NVIDIA_SMI_TIMEOUT_S = 5.0
MIB_PER_GB = 1024  # nvidia-smi counts in MiB


@dataclass(frozen=True)
class GpuMemory:
    used_gb: float
    total_gb: float

    @property
    def free_gb(self) -> float:
        return max(0.0, self.total_gb - self.used_gb)


def parse_nvidia_smi(text: str) -> Optional[GpuMemory]:
    """'used, total' in MiB for the first GPU (nvidia-smi --query-gpu=memory.used,memory.total ... nounits)."""
    lines = text.strip().splitlines()
    try:
        used, total = (float(value) / MIB_PER_GB for value in lines[0].split(','))
    except (IndexError, ValueError):
        return None
    return GpuMemory(used, total)


def gpu_memory() -> Optional[GpuMemory]:
    """VRAM in use on the first NVIDIA GPU, or None without one. Unlike torch, nvidia-smi opens no CUDA context."""
    command = ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S,
                                creationflags=local_llm.NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_nvidia_smi(result.stdout) if result.returncode == 0 else None


def uses_gpu(settings: dict) -> bool:
    """Whether a job puts models on the GPU: its image models, or the local LLM through Ollama on the GPU."""
    if settings.get('processing_device') == 'NVIDIA GPU':
        return True
    s = local_llm.llm_settings(settings)
    return local_llm.uses_llm(settings) and s['llm_server'] == 'Ollama' and s['llm_device'] == 'GPU'


def free_for_jobs(settings_list: Iterable[dict], log: local_llm.Log) -> Optional[GpuMemory]:
    """Worker thread, before a run: unload what the app's Ollama holds on the GPU, then read the card if a job
    needs it. Never raises: a model that will not unload must not stop the run.

    None when no job uses the GPU or there is no reading.
    """
    settings_list = list(settings_list)
    try:
        local_llm.free_vram(log, local_llm.local_roots(settings_list))
    except Exception as error:
        log('WARNING', f'Could not free the GPU memory Ollama holds: {error}')
    if not any(uses_gpu(settings) for settings in settings_list):
        return None
    memory = gpu_memory()
    if memory is not None:
        log('PIPELINE', f'VRAM before the run: {memory.used_gb:.1f} of {memory.total_gb:.1f} GB in use, '
                        f'{memory.free_gb:.1f} GB free.')
    return memory


def check_before_run(settings_list: Iterable[dict], log: local_llm.Log) -> Optional[GpuMemory]:
    """GUI thread, at Start: VRAM as the run will find it once it frees Ollama's models. Only reads, so quick.

    None when no job uses the GPU or there is no reading.
    """
    settings_list = list(settings_list)
    if not any(uses_gpu(settings) for settings in settings_list):
        return None
    memory = gpu_memory()
    if memory is None:
        return None
    held = local_llm.vram_held_gb(local_llm.local_roots(settings_list))
    others = GpuMemory(max(0.0, memory.used_gb - held), memory.total_gb)
    freed = f', plus {held:.1f} GB Ollama holds, which the run frees first' if held else ''
    log('PIPELINE', f'VRAM: {others.used_gb:.1f} of {others.total_gb:.1f} GB in use by other programs{freed}.')
    return others


def too_little(memory: Optional[GpuMemory]) -> bool:
    return memory is not None and memory.free_gb < MIN_FREE_VRAM_GB


def shortage_text(memory: GpuMemory) -> str:
    """What the user reads before a run that other programs leave too little VRAM for."""
    return (f'การ์ดจอว่าง {memory.free_gb:.1f} GB จาก {memory.total_gb:.1f} GB '
            f'(โปรแกรมอื่นใช้อยู่ {memory.used_gb:.1f} GB เช่น เกม หรือเบราว์เซอร์)\n\n'
            f'งานต้องการว่างอย่างน้อย {MIN_FREE_VRAM_GB:.0f} GB ถ้าเริ่มตอนนี้ งานอาจช้ามาก หรือหน่วยความจำไม่พอจนล้ม\n'
            'ปิดโปรแกรมเหล่านั้นก่อน หรือตั้ง Processing Device เป็น CPU')


def busy_reason(job_running: bool, visual_test_running: bool, llm_test_running: bool) -> Optional[str]:
    """Why nothing else may load models now, or None: on an 8 GB card one thing uses the GPU at a time."""
    if job_running:
        return 'กำลังรันงานอยู่ · ทดสอบได้เมื่องานเสร็จ หรือกด Stop'
    if visual_test_running:
        return 'กำลังรัน Visual Test อยู่ · รอให้เสร็จก่อน'
    if llm_test_running:
        return 'กำลังทดสอบ LLM อยู่ · รอให้เสร็จก่อน'
    return None

"""Termux‑compatible benchmark – returns a dict"""
import re

def run_benchmark():
    # CPU cores
    cpu_cores = 1
    try:
        with open('/proc/cpuinfo', 'r') as f:
            cpu_cores = sum(1 for line in f if line.startswith('processor'))
    except (OSError, ValueError, IndexError):
        pass
    # RAM
    ram_mb = 1024
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemTotal'):
                    ram_kb = int(re.findall(r'\d+', line)[0])
                    ram_mb = ram_kb // 1024
                    break
    except (OSError, ValueError, IndexError):
        pass
    # Disk – safe default
    disk_mb = 4096
    return {
        "cpu_cores": cpu_cores,
        "ram_mb": ram_mb,
        "gpus": [],
        "vram_mb": 0,
        "disk_mb": disk_mb,
        "network_mbps": 10
    }

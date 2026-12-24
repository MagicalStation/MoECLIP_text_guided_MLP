"""Per-server evaluation history for Linux/Slurm."""
import ast
import csv
import fcntl
import math
import os
import re
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARAMS = 'seed lr moe_num_experts train_lora_a balance_loss_lambda etf_loss_lambda semantic_weight'.split()
HEADER = ['server','run_id','method','train_dataset','test_dataset','epoch'] + PARAMS + [
    'pixel_auroc','pixel_ap','image_auroc','image_ap']


def server_name():
    local = ROOT / '.moe-server'
    name = os.getenv('MOE_SERVER_NAME') or (
        local.read_text().strip() if local.exists() else
        os.getenv('SLURM_CLUSTER_NAME') or socket.gethostname())
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', name):
        raise ValueError('Invalid MOE_SERVER_NAME')
    return name


def training_args(folder):
    log = folder / 'train.log'
    if log.exists():
        with log.open(errors='replace') as lines:
            for line in lines:
                if 'args: {' in line:
                    try:
                        return ast.literal_eval(line.partition('args: ')[2].strip())
                    except (SyntaxError, ValueError):
                        continue
    return {}


def record(folder, dataset, epoch, scores, method=None, options=None):
    values = list(map(float, scores))
    if len(values) != 4 or not all(math.isfinite(v) and 0 <= v <= 100 for v in values):
        raise ValueError('Expected four finite percentage metrics')
    folder = Path(folder).resolve()
    cfg = dict(options or {})
    cfg.update(training_args(folder))
    if not method:
        if cfg.get('frequency_setting') in ('S1', 'S2'):
            method = {'S1': 'S1 three-band attention', 'S2': 'S2 original + three-band attention'}[cfg['frequency_setting']]
        elif cfg.get('direct_beta'):
            method = 'T4 direct beta'
        elif cfg.get('dynamic_text'):
            method = 'T3 supervised dynamic' if cfg.get('semantic_weight') else 'T2 dynamic'
        else:
            method = 'T0 concat' if cfg.get('routing_type') == 'text_mlp' else 'FFT attention'
    run = folder.parent.name if folder.name.startswith('train_') else folder.name
    server = server_name()
    row = [server, os.getenv('MOE_RUN_ID') or run, method, cfg.get('dataset',''), dataset, str(int(epoch))]
    row.extend(str(cfg.get(key,'')) for key in PARAMS)
    row.extend(format(v,'.6f') for v in values)
    path = ROOT / 'result_sheets' / ('results_' + server + '.csv')
    path.parent.mkdir(exist_ok=True)
    with path.open('a+', encoding='utf-8', newline='') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        reader = csv.reader(file)
        header = next(reader, None)
        if header is not None and header != HEADER:
            raise ValueError('Unexpected columns in ' + str(path))
        if row in reader:
            return path
        file.seek(0, 2)
        writer = csv.writer(file, lineterminator='\n')
        if header is None:
            writer.writerow(HEADER)
        writer.writerow(row)
        file.flush()
    return path

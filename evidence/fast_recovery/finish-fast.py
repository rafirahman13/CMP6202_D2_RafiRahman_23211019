import hashlib, subprocess, sys, time, zipfile
from datetime import datetime, UTC
from pathlib import Path
from config import get_config
from src import plots, stages_evaluation, stages_extras
from src.context import Context
from src.report_numbers import write_model_card

base=Path(sys.argv[1])
status=base/"status.txt"
def record(s):
    msg=f"{datetime.now(UTC).isoformat(timespec='seconds')} {s}"
    print(msg,flush=True)
    with status.open("a",encoding="utf-8") as f: f.write(msg+"\n")
record("START fast_supplementary_recovery")
cfg=get_config(fast=True)
ctx=Context(cfg)
raw=cfg.log_dir/"test_access.log"
before=hashlib.sha256(raw.read_bytes()).digest()
conf=hashlib.sha256(cfg.final_config_path.read_bytes()).digest()
plots.set_style()
stages_evaluation.write_access_summary(ctx)
assert ctx.store.values["test.n_scoring_accesses"]>=1
ctx.store.save()
stages_extras.stage_extras(ctx)
write_model_card(ctx.store.values,cfg,cfg.out_dir/"MODEL_CARD.md")
ctx.store.save()
assert hashlib.sha256(raw.read_bytes()).digest()==before
assert hashlib.sha256(cfg.final_config_path.read_bytes()).digest()==conf
ctx.log.info("Fast supplementary recovery finished using saved results; raw test-access log unchanged")
record("EXIT fast_supplementary_recovery 0")
until=time.monotonic()+1800
while time.monotonic()<until:
    st=status.read_text(encoding="utf-8")
    exits=[l for l in st.splitlines() if "EXIT 06_explainability_errors_utf8 " in l]
    if exits:
        if not exits[-1].endswith(" 0"): raise RuntimeError(exits[-1])
        break
    time.sleep(2)
else:
    raise TimeoutError("waiting for notebook retry")
record("START project_rerun_zip_recovery")
p=subprocess.run([sys.executable,str(base/"package.py"),str(base),sys.argv[2],"--package-only"])
record(f"EXIT project_rerun_zip_recovery {p.returncode}")
sys.exit(p.returncode)

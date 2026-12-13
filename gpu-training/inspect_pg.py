import pkgutil, importlib, mujoco_playground as mp
from importlib import metadata
md = metadata.metadata("playground")
print({k: md.get(k) for k in ("Name", "Version", "Author-email", "License", "License-Expression", "Project-URL")})
print([u for u in (md.get_all("Project-URL") or [])])
for sub in ("tasks", "robots", "rl"):
    m = importlib.import_module(f"mujoco_playground.{sub}")
    print(sub, ":", [a for a in dir(m) if not a.startswith("_")][:60])

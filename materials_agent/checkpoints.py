from pathlib import Path

from .tasks import TaskStore


class CheckpointMismatch(ValueError):
    pass


class OptimizationCheckpoint:
    def __init__(self, db: Path, task_id: str, token: str, restart: Path):
        self.store = TaskStore(db)
        self.task_id = task_id
        self.token = token
        self.restart = restart

    def load(self, fingerprint: str) -> dict | None:
        snapshot = self.store.load_checkpoint(self.task_id, self.token)
        if snapshot is None:
            return None
        if snapshot.get("fingerprint") != fingerprint:
            raise CheckpointMismatch("优化输入、方法或 ASE 版本已变化，无法继续旧断点")
        self.restart.write_text(snapshot["restart"], encoding="utf-8")
        return snapshot

    def save(self, fingerprint: str, optimizer, atoms, trajectory: list, frames: list) -> None:
        snapshot = {
            "fingerprint": fingerprint, "step": optimizer.nsteps, "restart": self.restart.read_text(encoding="utf-8"),
            "positions": atoms.positions.tolist(), "cell": atoms.cell.array.tolist(),
            "trajectory": trajectory, "frames": frames,
        }
        if hasattr(optimizer, "Nsteps"):
            snapshot["fire"] = {"dt": optimizer.dt, "a": optimizer.a, "Nsteps": optimizer.Nsteps}
        if not self.store.save_checkpoint(self.task_id, self.token, snapshot):
            raise CheckpointMismatch("计算租约失效，不能保存优化断点")

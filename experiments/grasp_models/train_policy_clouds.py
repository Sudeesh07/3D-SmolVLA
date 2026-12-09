"""Fine-tune the grasp-conditioned action expert with matched minibatches across four arms."""
import sys
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from policy_clouds import BASE, CHUNK, FUSION_CAMERAS
from smolvla3d.fusion.tokens import GeometryTokenizer, ROLE_MANIP
from smolvla3d.vla.smolvla_injection import attach_geometry_injection
from smolvla3d.vla.smolvla_policy import OracleWaypointAgent, STATE_KEY, load_agent

ARMS = ("baseline", "observed", "completed", "confident")
STEPS, BATCH, MICRO = 20000, 32, 8
CLOUD = ("anchors", "tokens", "valid", "observed", "inferred", "conf", "ok")


class Adapter(nn.Module):
    def __init__(self, policy, arm, device):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        if arm != "baseline":
            self.tokenizer = GeometryTokenizer().to(device)
            self.injector = attach_geometry_injection(policy, d_geo=128, device=device)

    def context(self, data, ee, mode="normal"):
        if self.arm == "baseline" or mode == "remove":
            return nullcontext()
        ok = data["ok"][:, None]
        obj = dict(role=torch.full((len(ee),), ROLE_MANIP, device=ee.device, dtype=torch.long),
                   obs=data["observed"], obs_mask=ok.expand_as(data["observed"][..., 0]))
        if self.arm != "observed":
            measured = self.arm == "confident" and mode != "uniform_conf"
            conf = data["conf"] if measured else torch.ones_like(data["conf"])
            obj.update(inf=data["inferred"], inf_mask=ok.expand_as(conf), confidence=conf)
        tok = self.tokenizer(data, ee, [obj])
        return self.injector.geometry(self.tokenizer.to_context(tok, self.arm == "confident"))


def agent_for(arm, device="cuda"):
    agent = load_agent(str(BASE), device=device, n_action_steps=10)
    if not isinstance(agent, OracleWaypointAgent) or agent.policy.config.chunk_size != CHUNK:
        raise ValueError(f"unexpected base checkpoint {BASE}")
    torch.manual_seed(0)
    adapter = Adapter(agent.policy, arm, device)
    return agent, adapter


class Frames:
    def __init__(self, root, arm):
        keys = ["rgb", "state", "waypoint", "ee", "action", "pad"]
        if arm != "baseline":
            keys += list(CLOUD)
        parts = {k: [] for k in keys}
        tasks = []
        for i in range(12):
            with h5py.File(root / "cache" / f"{i:02d}.h5", "r") as file:
                for ep in file.values():
                    tasks.extend([str(ep.attrs["task"])] * len(ep["state"]))
                    for k in keys:
                        parts[k].append(ep[k][:])
        self.arr = {k: np.concatenate(parts.pop(k)) for k in keys}
        self.task = tasks

    def batch(self, ids, agent):
        arr = self.arr
        rgb = torch.from_numpy(arr["rgb"][ids])
        raw = {key: rgb[:, FUSION_CAMERAS.index(cam)].permute(0, 3, 1, 2).float()/255
               for key, cam in agent.cameras.items()}
        raw.update({STATE_KEY: torch.from_numpy(arr["state"][ids]), "action": torch.from_numpy(arr["action"][ids]),
                    "action_is_pad": torch.from_numpy(arr["pad"][ids]), "task": [self.task[i] for i in ids]})
        batch = agent.pre(raw)
        def gpu(key):
            return torch.from_numpy(arr[key][ids]).to(agent.device)
        batch[STATE_KEY] = torch.cat([batch[STATE_KEY], gpu("waypoint")], -1)
        return batch, {k: gpu(k) for k in CLOUD if k in arr}, gpu("ee")


@torch.no_grad()
def check_initial_actions(agent, adapter, dataset):
    agent.policy.eval()
    batch, cloud, ee = dataset.batch([0], agent)
    torch.manual_seed(123)
    before = agent.policy.predict_action_chunk(dict(batch)).clone()
    agent.policy.reset()
    torch.manual_seed(123)
    with adapter.context(cloud, ee):
        after = agent.policy.predict_action_chunk(dict(batch))
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    if adapter.arm != "baseline" and not adapter.injector.calls:
        raise RuntimeError("geometry hooks did not run")
    print("zero-init action chunk identical", flush=True)
    agent.policy.reset()


def train(root, arm):
    dest = root / arm
    dest.mkdir(parents=True, exist_ok=True)
    agent, adapter = agent_for(arm)
    model = agent.policy
    data = Frames(root, arm)
    print("training frames", len(data.task), flush=True)
    check_initial_actions(agent, adapter, data)
    model.train()
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW([*params.values(), *adapter.parameters()], lr=1e-5, betas=(0.9, 0.95), weight_decay=1e-10)
    path = dest / "checkpoint.pt"
    start = 0
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        adapter.load_state_dict(ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["step"]
        del ck
    for step in range(start + 1, STEPS + 1):
        torch.manual_seed(step)
        ids = np.random.default_rng(step).integers(len(data.task), size=BATCH)
        opt.zero_grad(set_to_none=True)
        total = 0.
        for sub in np.split(ids, BATCH // MICRO):
            batch, cloud, ee = data.batch(sub, agent)
            with adapter.context(cloud, ee), torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model(batch)
                loss = loss * (MICRO / BATCH)
            loss.backward()
            total += loss.detach().item()
        norm = torch.nn.utils.clip_grad_norm_([*params.values(), *adapter.parameters()], 10., error_if_nonfinite=True)
        if step == 1 and arm != "baseline":
            if not any(b.zero_out.weight.grad.abs().max().item() > 0 for b in adapter.injector.blocks):
                raise RuntimeError("no action-loss gradient reached geometry injection")
        opt.step()
        if step == 1 or step % 100 == 0:
            print(step, "loss", total, "gradient norm", float(norm), flush=True)
        if step % 500 == 0 or step == STEPS:
            tmp = path.with_suffix(".partial")
            torch.save(dict(step=step, arm=arm, base=str(BASE), batch=BATCH, model={k: v.detach() for k,v in params.items()},
                            adapter=adapter.state_dict(), optimizer=opt.state_dict()), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    train(Path(sys.argv[1]), sys.argv[2])

